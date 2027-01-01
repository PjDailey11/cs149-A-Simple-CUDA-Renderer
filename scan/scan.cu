#include <stdio.h>

#include <cuda.h>
#include <cuda_runtime.h>

#include <driver_functions.h>

#include <thrust/scan.h>
#include <thrust/device_ptr.h>
#include <thrust/device_malloc.h>
#include <thrust/device_free.h>

#include "CycleTimer.h"

#define THREADS_PER_BLOCK 256


// helper function to round an integer up to the next power of 2
static inline int nextPow2(int n) {
    n--;
    n |= n >> 1;
    n |= n >> 2;
    n |= n >> 4;
    n |= n >> 8;
    n |= n >> 16;
    n++;
    return n;
}

// Both sweep kernels use one thread per iteration of the inner parallel
// loop, so a level with `tasks` independent pairs launches only `tasks`
// useful threads. Thread i owns the block of length 2 * half that starts
// at i * 2 * half, so no two threads touch the same element.
__global__ void upsweep_kernel(int* data, int half, int tasks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tasks)
        return;

    int base = i * 2 * half;
    data[base + 2 * half - 1] += data[base + half - 1];
}

__global__ void downsweep_kernel(int* data, int half, int tasks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tasks)
        return;

    int base = i * 2 * half;
    int left = data[base + half - 1];
    data[base + half - 1] = data[base + 2 * half - 1];
    data[base + 2 * half - 1] += left;
}

// exclusive_scan --
//
// Implementation of an exclusive scan on global memory array `input`,
// with results placed in global memory `result`.
//
// N is the logical size of the input and output arrays, however
// students can assume that both the start and result arrays we
// allocated with next power-of-two sizes as described by the comments
// in cudaScan().  This is helpful, since your parallel scan
// will likely write to memory locations beyond N, but of course not
// greater than N rounded up to the next power of 2.
//
// Also, as per the comments in cudaScan(), you can implement an
// "in-place" scan, since the timing harness makes a copy of input and
// places it in result
void exclusive_scan(int* input, int N, int* result)
{

    // Work-efficient scan (upsweep then downsweep), done in place on
    // `result`, which the caller has already filled with the input. The
    // buffers hold nextPow2(N) elements, so the tree is always complete.
    // O(N) total work, O(log N) kernel launches, no extra memory.
    const int length = nextPow2(N);

    // Launches on the default stream run in order, so each level sees the
    // previous level's writes without an explicit synchronize.
    for (int half = 1; half <= length / 2; half *= 2) {
        int tasks = length / (2 * half);
        int blocks = (tasks + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        upsweep_kernel<<<blocks, THREADS_PER_BLOCK>>>(result, half, tasks);
    }

    // The root holds the total; replace it with the identity.
    const int zero = 0;
    cudaMemcpy(result + length - 1, &zero, sizeof(int), cudaMemcpyHostToDevice);

    for (int half = length / 2; half >= 1; half /= 2) {
        int tasks = length / (2 * half);
        int blocks = (tasks + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
        downsweep_kernel<<<blocks, THREADS_PER_BLOCK>>>(result, half, tasks);
    }
}


//
// cudaScan --
//
// This function is a timing wrapper around the student's
// implementation of scan - it copies the input to the GPU
// and times the invocation of the exclusive_scan() function
// above. Students should not modify it.
double cudaScan(int* inarray, int* end, int* resultarray)
{
    int* device_result;
    int* device_input;
    int N = end - inarray;  

    // This code rounds the arrays provided to exclusive_scan up
    // to a power of 2, but elements after the end of the original
    // input are left uninitialized and not checked for correctness.
    //
    // Student implementations of exclusive_scan may assume an array's
    // allocated length is a power of 2 for simplicity. This will
    // result in extra work on non-power-of-2 inputs, but it's worth
    // the simplicity of a power of two only solution.

    int rounded_length = nextPow2(end - inarray);
    
    cudaMalloc((void **)&device_result, sizeof(int) * rounded_length);
    cudaMalloc((void **)&device_input, sizeof(int) * rounded_length);

    // For convenience, both the input and output vectors on the
    // device are initialized to the input values. This means that
    // students are free to implement an in-place scan on the result
    // vector if desired.  If you do this, you will need to keep this
    // in mind when calling exclusive_scan from find_repeats.
    cudaMemcpy(device_input, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(device_result, inarray, (end - inarray) * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    exclusive_scan(device_input, N, device_result);

    // Wait for completion
    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
       
    cudaMemcpy(resultarray, device_result, (end - inarray) * sizeof(int), cudaMemcpyDeviceToHost);

    double overallDuration = endTime - startTime;
    return overallDuration; 
}


// cudaScanThrust --
//
// Wrapper around the Thrust library's exclusive scan function
// As above in cudaScan(), this function copies the input to the GPU
// and times only the execution of the scan itself.
//
// Students are not expected to produce implementations that achieve
// performance that is competition to the Thrust version, but it is fun to try.
double cudaScanThrust(int* inarray, int* end, int* resultarray) {

    int length = end - inarray;
    thrust::device_ptr<int> d_input = thrust::device_malloc<int>(length);
    thrust::device_ptr<int> d_output = thrust::device_malloc<int>(length);
    
    cudaMemcpy(d_input.get(), inarray, length * sizeof(int), cudaMemcpyHostToDevice);

    double startTime = CycleTimer::currentSeconds();

    thrust::exclusive_scan(d_input, d_input + length, d_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();
   
    cudaMemcpy(resultarray, d_output.get(), length * sizeof(int), cudaMemcpyDeviceToHost);

    thrust::device_free(d_input);
    thrust::device_free(d_output);

    double overallDuration = endTime - startTime;
    return overallDuration; 
}


// flags[i] = 1 where input[i] == input[i + 1].  The last element has no
// neighbour, so it is always 0.
__global__ void flag_repeats_kernel(const int* input, int length, int* flags) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= length)
        return;

    flags[i] = (i + 1 < length && input[i] == input[i + 1]) ? 1 : 0;
}

// The scan of the flags gives each repeat its slot in the output, so
// every writing thread has a distinct destination.
__global__ void scatter_repeats_kernel(const int* input, const int* slots, int length, int* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i + 1 >= length)
        return;

    if (input[i] == input[i + 1])
        output[slots[i]] = i;
}

// find_repeats --
//
// Given an array of integers `device_input`, returns an array of all
// indices `i` for which `device_input[i] == device_input[i+1]`.
//
// Returns the total number of pairs found
int find_repeats(int* device_input, int length, int* device_output) {

    // Flag, scan, scatter: O(length) work and O(log length) kernel
    // launches, using one temporary int array.
    if (length < 2)
        return 0;

    int* slots = nullptr;
    cudaMalloc(&slots, sizeof(int) * nextPow2(length));

    int blocks = (length + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    flag_repeats_kernel<<<blocks, THREADS_PER_BLOCK>>>(device_input, length, slots);

    // in place: flags become output slots
    exclusive_scan(slots, length, slots);

    // The last flag is 0, so the last scanned value is the total count.
    int count = 0;
    cudaMemcpy(&count, slots + length - 1, sizeof(int), cudaMemcpyDeviceToHost);

    scatter_repeats_kernel<<<blocks, THREADS_PER_BLOCK>>>(device_input, slots, length, device_output);
    cudaDeviceSynchronize();

    cudaFree(slots);
    return count;
}


//
// cudaFindRepeats --
//
// Timing wrapper around find_repeats. You should not modify this function.
double cudaFindRepeats(int *input, int length, int *output, int *output_length) {

    int *device_input;
    int *device_output;
    int rounded_length = nextPow2(length);
    
    cudaMalloc((void **)&device_input, rounded_length * sizeof(int));
    cudaMalloc((void **)&device_output, rounded_length * sizeof(int));
    cudaMemcpy(device_input, input, length * sizeof(int), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    double startTime = CycleTimer::currentSeconds();
    
    int result = find_repeats(device_input, length, device_output);

    cudaDeviceSynchronize();
    double endTime = CycleTimer::currentSeconds();

    // set output count and results array
    *output_length = result;
    cudaMemcpy(output, device_output, length * sizeof(int), cudaMemcpyDeviceToHost);

    cudaFree(device_input);
    cudaFree(device_output);

    float duration = endTime - startTime; 
    return duration;
}



void printCudaInfo()
{
    int deviceCount = 0;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++)
    {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n",
               static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n"); 
}
