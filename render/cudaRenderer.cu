#include <string>
#include <algorithm>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>
#include <driver_functions.h>

#include <thrust/binary_search.h>
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/scan.h>
#include <thrust/sort.h>

#include "cudaRenderer.h"
#include "image.h"
#include "noise.h"
#include "sceneLoader.h"
#include "util.h"

////////////////////////////////////////////////////////////////////////////////////////
// Putting all the cuda kernels here
///////////////////////////////////////////////////////////////////////////////////////

struct GlobalConstants {

    SceneName sceneName;

    int numCircles;
    float* position;
    float* velocity;
    float* color;
    float* radius;

    int imageWidth;
    int imageHeight;
    float* imageData;
};

// Side length, in pixels, of a screen tile.  One thread block renders
// one tile, so the block has TILE_SIZE * TILE_SIZE threads.
#ifndef TILE_SIZE
#define TILE_SIZE 16
#endif

#define BINNING_THREADS_PER_BLOCK 256

// Scenes with at most this many circles skip binning.
#define DIRECT_RENDER_MAX_CIRCLES 16

// Report a failed CUDA runtime call with its location and stop.
#define checkCuda(call) checkCudaError((call), __FILE__, __LINE__)
static void checkCudaError(cudaError_t code, const char* file, int line) {
    if (code != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s at %s:%d\n", cudaGetErrorString(code), file, line);
        exit(EXIT_FAILURE);
    }
}

// Global variable that is in scope, but read-only, for all cuda
// kernels.  The __constant__ modifier designates this variable will
// be stored in special "constant" memory on the GPU. (we didn't talk
// about this type of memory in class, but constant memory is a fast
// place to put read-only variables).
__constant__ GlobalConstants cuConstRendererParams;

// read-only lookup tables used to quickly compute noise (needed by
// advanceAnimation for the snowflake scene)
__constant__ int    cuConstNoiseYPermutationTable[256];
__constant__ int    cuConstNoiseXPermutationTable[256];
__constant__ float  cuConstNoise1DValueTable[256];

// color ramp table needed for the color ramp lookup shader
#define COLOR_MAP_SIZE 5
__constant__ float  cuConstColorRamp[COLOR_MAP_SIZE][3];


// including parts of the CUDA code from external files to keep this
// file simpler and to seperate code that should not be modified
#include "noiseCuda.cu_inl"
#include "lookupColor.cu_inl"
#include "circleBoxTest.cu_inl"


// kernelClearImageSnowflake -- (CUDA device code)
//
// Clear the image, setting the image to the white-gray gradation that
// is used in the snowflake image
__global__ void kernelClearImageSnowflake() {

    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float shade = .4f + .45f * static_cast<float>(height-imageY) / height;
    float4 value = make_float4(shade, shade, shade, 1.f);

    // write to global memory: As an optimization, I use a float4
    // store, that results in more efficient code than if I coded this
    // up as four seperate fp32 stores.
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

// kernelClearImage --  (CUDA device code)
//
// Clear the image, setting all pixels to the specified color rgba
__global__ void kernelClearImage(float r, float g, float b, float a) {

    int imageX = blockIdx.x * blockDim.x + threadIdx.x;
    int imageY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (imageX >= width || imageY >= height)
        return;

    int offset = 4 * (imageY * width + imageX);
    float4 value = make_float4(r, g, b, a);

    // write to global memory: As an optimization, I use a float4
    // store, that results in more efficient code than if I coded this
    // up as four seperate fp32 stores.
    *(float4*)(&cuConstRendererParams.imageData[offset]) = value;
}

// kernelAdvanceFireWorks
// 
// Update the position of the fireworks (if circle is firework)
__global__ void kernelAdvanceFireWorks() {
    const float dt = 1.f / 60.f;
    const float pi = 3.14159;
    const float maxDist = 0.25f;

    float* velocity = cuConstRendererParams.velocity;
    float* position = cuConstRendererParams.position;
    float* radius = cuConstRendererParams.radius;

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles)
        return;

    if (0 <= index && index < NUM_FIREWORKS) { // firework center; no update 
        return;
    }

    // determine the fire-work center/spark indices
    int fIdx = (index - NUM_FIREWORKS) / NUM_SPARKS;
    int sfIdx = (index - NUM_FIREWORKS) % NUM_SPARKS;

    int index3i = 3 * fIdx;
    int sIdx = NUM_FIREWORKS + fIdx * NUM_SPARKS + sfIdx;
    int index3j = 3 * sIdx;

    float cx = position[index3i];
    float cy = position[index3i+1];

    // update position
    position[index3j] += velocity[index3j] * dt;
    position[index3j+1] += velocity[index3j+1] * dt;

    // fire-work sparks
    float sx = position[index3j];
    float sy = position[index3j+1];

    // compute vector from firework-spark
    float cxsx = sx - cx;
    float cysy = sy - cy;

    // compute distance from fire-work 
    float dist = sqrt(cxsx * cxsx + cysy * cysy);
    if (dist > maxDist) { // restore to starting position 
        // random starting position on fire-work's rim
        float angle = (sfIdx * 2 * pi)/NUM_SPARKS;
        float sinA = sin(angle);
        float cosA = cos(angle);
        float x = cosA * radius[fIdx];
        float y = sinA * radius[fIdx];

        position[index3j] = position[index3i] + x;
        position[index3j+1] = position[index3i+1] + y;
        position[index3j+2] = 0.0f;

        // travel scaled unit length 
        velocity[index3j] = cosA/5.0;
        velocity[index3j+1] = sinA/5.0;
        velocity[index3j+2] = 0.0f;
    }
}

// kernelAdvanceHypnosis   
//
// Update the radius/color of the circles
__global__ void kernelAdvanceHypnosis() { 
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles) 
        return; 

    float* radius = cuConstRendererParams.radius; 

    float cutOff = 0.5f;
    // place circle back in center after reaching threshold radisus 
    if (radius[index] > cutOff) { 
        radius[index] = 0.02f; 
    } else { 
        radius[index] += 0.01f; 
    }   
}   


// kernelAdvanceBouncingBalls
// 
// Update the positino of the balls
__global__ void kernelAdvanceBouncingBalls() { 
    const float dt = 1.f / 60.f;
    const float kGravity = -2.8f; // sorry Newton
    const float kDragCoeff = -0.8f;
    const float epsilon = 0.001f;

    int index = blockIdx.x * blockDim.x + threadIdx.x; 
   
    if (index >= cuConstRendererParams.numCircles) 
        return; 

    float* velocity = cuConstRendererParams.velocity; 
    float* position = cuConstRendererParams.position; 

    int index3 = 3 * index;
    // reverse velocity if center position < 0
    float oldVelocity = velocity[index3+1];
    float oldPosition = position[index3+1];

    if (oldVelocity == 0.f && oldPosition == 0.f) { // stop-condition 
        return;
    }

    if (position[index3+1] < 0 && oldVelocity < 0.f) { // bounce ball 
        velocity[index3+1] *= kDragCoeff;
    }

    // update velocity: v = u + at (only along y-axis)
    velocity[index3+1] += kGravity * dt;

    // update positions (only along y-axis)
    position[index3+1] += velocity[index3+1] * dt;

    if (fabsf(velocity[index3+1] - oldVelocity) < epsilon
        && oldPosition < 0.0f
        && fabsf(position[index3+1]-oldPosition) < epsilon) { // stop ball 
        velocity[index3+1] = 0.f;
        position[index3+1] = 0.f;
    }
}

// kernelAdvanceSnowflake -- (CUDA device code)
//
// move the snowflake animation forward one time step.  Updates circle
// positions and velocities.  Note how the position of the snowflake
// is reset if it moves off the left, right, or bottom of the screen.
__global__ void kernelAdvanceSnowflake() {

    int index = blockIdx.x * blockDim.x + threadIdx.x;

    if (index >= cuConstRendererParams.numCircles)
        return;

    const float dt = 1.f / 60.f;
    const float kGravity = -1.8f; // sorry Newton
    const float kDragCoeff = 2.f;

    int index3 = 3 * index;

    float* positionPtr = &cuConstRendererParams.position[index3];
    float* velocityPtr = &cuConstRendererParams.velocity[index3];

    // loads from global memory
    float3 position = *((float3*)positionPtr);
    float3 velocity = *((float3*)velocityPtr);

    // hack to make farther circles move more slowly, giving the
    // illusion of parallax
    float forceScaling = fmin(fmax(1.f - position.z, .1f), 1.f); // clamp

    // add some noise to the motion to make the snow flutter
    float3 noiseInput;
    noiseInput.x = 10.f * position.x;
    noiseInput.y = 10.f * position.y;
    noiseInput.z = 255.f * position.z;
    float2 noiseForce = cudaVec2CellNoise(noiseInput, index);
    noiseForce.x *= 7.5f;
    noiseForce.y *= 5.f;

    // drag
    float2 dragForce;
    dragForce.x = -1.f * kDragCoeff * velocity.x;
    dragForce.y = -1.f * kDragCoeff * velocity.y;

    // update positions
    position.x += velocity.x * dt;
    position.y += velocity.y * dt;

    // update velocities
    velocity.x += forceScaling * (noiseForce.x + dragForce.y) * dt;
    velocity.y += forceScaling * (kGravity + noiseForce.y + dragForce.y) * dt;

    float radius = cuConstRendererParams.radius[index];

    // if the snowflake has moved off the left, right or bottom of
    // the screen, place it back at the top and give it a
    // pseudorandom x position and velocity.
    if ( (position.y + radius < 0.f) ||
         (position.x + radius) < -0.f ||
         (position.x - radius) > 1.f)
    {
        noiseInput.x = 255.f * position.x;
        noiseInput.y = 255.f * position.y;
        noiseInput.z = 255.f * position.z;
        noiseForce = cudaVec2CellNoise(noiseInput, index);

        position.x = .5f + .5f * noiseForce.x;
        position.y = 1.35f + radius;

        // restart from 0 vertical velocity.  Choose a
        // pseudo-random horizontal velocity.
        velocity.x = 2.f * noiseForce.y;
        velocity.y = 0.f;
    }

    // store updated positions and velocities to global memory
    *((float3*)positionPtr) = position;
    *((float3*)velocityPtr) = velocity;
}

// shadePixel -- (CUDA device code)
//
// given a pixel and a circle, determines the contribution to the
// pixel from the circle and blends it into `color`.  `color` is a
// register-resident accumulator owned by the one thread that renders
// this pixel, so the blend needs no atomics.
__device__ __inline__ void
shadePixel(int circleIndex, float2 pixelCenter, float3 p, float4& color) {

    float diffX = p.x - pixelCenter.x;
    float diffY = p.y - pixelCenter.y;
    float pixelDist = diffX * diffX + diffY * diffY;

    float rad = cuConstRendererParams.radius[circleIndex];;
    float maxDist = rad * rad;

    // circle does not contribute to the image
    if (pixelDist > maxDist)
        return;

    float3 rgb;
    float alpha;

    // there is a non-zero contribution.  Now compute the shading value

    // suggestion: This conditional is in the inner loop.  Although it
    // will evaluate the same for all threads, there is overhead in
    // setting up the lane masks etc to implement the conditional.  It
    // would be wise to perform this logic outside of the loop next in
    // kernelRenderCircles.  (If feeling good about yourself, you
    // could use some specialized template magic).
    if (cuConstRendererParams.sceneName == SNOWFLAKES || cuConstRendererParams.sceneName == SNOWFLAKES_SINGLE_FRAME) {

        const float kCircleMaxAlpha = .5f;
        const float falloffScale = 4.f;

        float normPixelDist = sqrt(pixelDist) / rad;
        rgb = lookupColor(normPixelDist);

        float maxAlpha = .6f + .4f * (1.f-p.z);
        maxAlpha = kCircleMaxAlpha * fmaxf(fminf(maxAlpha, 1.f), 0.f); // kCircleMaxAlpha * clamped value
        alpha = maxAlpha * exp(-1.f * falloffScale * normPixelDist * normPixelDist);

    } else {
        // simple: each circle has an assigned color
        int index3 = 3 * circleIndex;
        rgb = *(float3*)&(cuConstRendererParams.color[index3]);
        alpha = .5f;
    }

    float oneMinusAlpha = 1.f - alpha;

    color.x = alpha * rgb.x + oneMinusAlpha * color.x;
    color.y = alpha * rgb.y + oneMinusAlpha * color.y;
    color.z = alpha * rgb.z + oneMinusAlpha * color.z;
    color.w = alpha + color.w;
}

// Inclusive range of tiles overlapped by a circle's bounding box.  The
// range is empty (min > max) when the circle is entirely off screen.
struct TileRange {
    int minX, maxX, minY, maxY;
};

__device__ __inline__ TileRange circleTileRange(float3 p, float rad) {
    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    int minX = static_cast<int>(floorf((p.x - rad) * width));
    int maxX = static_cast<int>(ceilf((p.x + rad) * width));
    int minY = static_cast<int>(floorf((p.y - rad) * height));
    int maxY = static_cast<int>(ceilf((p.y + rad) * height));

    TileRange range = { 0, -1, 0, -1 };
    if (maxX < 0 || maxY < 0 || minX >= width || minY >= height)
        return range;

    range.minX = max(minX, 0) / TILE_SIZE;
    range.maxX = min(maxX, width - 1) / TILE_SIZE;
    range.minY = max(minY, 0) / TILE_SIZE;
    range.maxY = min(maxY, height - 1) / TILE_SIZE;
    return range;
}

__device__ __inline__ bool circleTouchesTile(float3 p, float rad, int tileX, int tileY) {
    float invWidth = 1.f / cuConstRendererParams.imageWidth;
    float invHeight = 1.f / cuConstRendererParams.imageHeight;

    return circleInBox(p.x, p.y, rad,
                       tileX * TILE_SIZE * invWidth, (tileX + 1) * TILE_SIZE * invWidth,
                       (tileY + 1) * TILE_SIZE * invHeight, tileY * TILE_SIZE * invHeight);
}

// kernelCountTiles -- (CUDA device code)
//
// One thread per circle: count the tiles the circle touches.
__global__ void kernelCountTiles(int* counts) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles)
        return;

    float3 p = *(float3*)(&cuConstRendererParams.position[3 * index]);
    float rad = cuConstRendererParams.radius[index];
    TileRange range = circleTileRange(p, rad);

    int count = 0;
    for (int tileY = range.minY; tileY <= range.maxY; tileY++)
        for (int tileX = range.minX; tileX <= range.maxX; tileX++)
            if (circleTouchesTile(p, rad, tileX, tileY))
                count++;

    counts[index] = count;
}

// kernelEmitPairs -- (CUDA device code)
//
// One thread per circle: write its (tile, circle) pairs starting at the
// circle's offset.  Offsets grow with the circle index, so the pair
// list is in circle input order.
__global__ void kernelEmitPairs(const int* offsets, int tilesX, int* pairTile, int* pairCircle) {

    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cuConstRendererParams.numCircles)
        return;

    float3 p = *(float3*)(&cuConstRendererParams.position[3 * index]);
    float rad = cuConstRendererParams.radius[index];
    TileRange range = circleTileRange(p, rad);

    int out = offsets[index];
    for (int tileY = range.minY; tileY <= range.maxY; tileY++) {
        for (int tileX = range.minX; tileX <= range.maxX; tileX++) {
            if (circleTouchesTile(p, rad, tileX, tileY)) {
                pairTile[out] = tileY * tilesX + tileX;
                pairCircle[out] = index;
                out++;
            }
        }
    }
}

// kernelRenderPixels -- (CUDA device code)
//
// Used for scenes with only a few circles, where building tile lists
// costs more than it saves.  It walks every circle in input order
// and blends the ones that cover the pixel.  Ordering holds because a
// single thread applies all updates to its pixel sequentially, and
// atomicity holds because no other thread touches that pixel.
__global__ void kernelRenderPixels() {

    int pixelX = blockIdx.x * blockDim.x + threadIdx.x;
    int pixelY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (pixelX >= width || pixelY >= height)
        return;

    // Multiply by the reciprocal, as the reference renderer does.  A
    // division rounds differently at sizes such as 768 and changes which
    // pixels fall exactly on a circle's edge.
    float invWidth = 1.f / width;
    float invHeight = 1.f / height;
    float2 pixelCenterNorm = make_float2(invWidth * (static_cast<float>(pixelX) + 0.5f),
                                         invHeight * (static_cast<float>(pixelY) + 0.5f));

    float4* imgPtr = (float4*)(&cuConstRendererParams.imageData[4 * (pixelY * width + pixelX)]);
    float4 color = *imgPtr;

    for (int index = 0; index < cuConstRendererParams.numCircles; index++) {
        float3 p = *(float3*)(&cuConstRendererParams.position[3 * index]);
        shadePixel(index, pixelCenterNorm, p, color);
    }

    *imgPtr = color;
}

// kernelRenderTiles -- (CUDA device code)
//
// One block per tile, one thread per pixel.  Each thread walks only the
// circles binned to its tile, still in input order, and writes its
// pixel once.
__global__ void kernelRenderTiles(const int* tileStart, const int* pairCircle) {

    int pixelX = blockIdx.x * blockDim.x + threadIdx.x;
    int pixelY = blockIdx.y * blockDim.y + threadIdx.y;

    int width = cuConstRendererParams.imageWidth;
    int height = cuConstRendererParams.imageHeight;

    if (pixelX >= width || pixelY >= height)
        return;

    int tile = blockIdx.y * gridDim.x + blockIdx.x;
    int begin = tileStart[tile];
    int end = tileStart[tile + 1];
    if (begin == end)
        return;

    // Multiply by the reciprocal, as the reference renderer does.  A
    // division rounds differently at sizes such as 768 and changes which
    // pixels fall exactly on a circle's edge.
    float invWidth = 1.f / width;
    float invHeight = 1.f / height;
    float2 pixelCenterNorm = make_float2(invWidth * (static_cast<float>(pixelX) + 0.5f),
                                         invHeight * (static_cast<float>(pixelY) + 0.5f));

    float4* imgPtr = (float4*)(&cuConstRendererParams.imageData[4 * (pixelY * width + pixelX)]);
    float4 color = *imgPtr;

    for (int i = begin; i < end; i++) {
        int index = pairCircle[i];
        float3 p = *(float3*)(&cuConstRendererParams.position[3 * index]);
        shadePixel(index, pixelCenterNorm, p, color);
    }

    *imgPtr = color;
}

////////////////////////////////////////////////////////////////////////////////////////


CudaRenderer::CudaRenderer() {
    image = NULL;

    numCircles = 0;
    position = NULL;
    velocity = NULL;
    color = NULL;
    radius = NULL;

    cudaDevicePosition = NULL;
    cudaDeviceVelocity = NULL;
    cudaDeviceColor = NULL;
    cudaDeviceRadius = NULL;
    cudaDeviceImageData = NULL;

    tilesX = 0;
    tilesY = 0;
    pairCapacity = 0;
    cudaDeviceCircleOffsets = NULL;
    cudaDeviceTileStart = NULL;
    cudaDevicePairTile = NULL;
    cudaDevicePairCircle = NULL;
}

CudaRenderer::~CudaRenderer() {

    if (image) {
        delete image;
    }

    if (position) {
        delete [] position;
        delete [] velocity;
        delete [] color;
        delete [] radius;
    }

    if (cudaDevicePosition) {
        cudaFree(cudaDevicePosition);
        cudaFree(cudaDeviceVelocity);
        cudaFree(cudaDeviceColor);
        cudaFree(cudaDeviceRadius);
        cudaFree(cudaDeviceImageData);
        cudaFree(cudaDeviceCircleOffsets);
        cudaFree(cudaDeviceTileStart);
        cudaFree(cudaDevicePairTile);
        cudaFree(cudaDevicePairCircle);
    }
}

const Image*
CudaRenderer::getImage() {

    // need to copy contents of the rendered image from device memory
    // before we expose the Image object to the caller

    printf("Copying image data from device\n");

    cudaMemcpy(image->data,
               cudaDeviceImageData,
               sizeof(float) * 4 * image->width * image->height,
               cudaMemcpyDeviceToHost);

    return image;
}

void
CudaRenderer::loadScene(SceneName scene, int seed) {
    sceneName = scene;
    loadCircleScene(sceneName, numCircles, position, velocity, color, radius, seed);
}

void
CudaRenderer::setup() {

    int deviceCount = 0;
    std::string name;
    cudaError_t err = cudaGetDeviceCount(&deviceCount);

    printf("---------------------------------------------------------\n");
    printf("Initializing CUDA for CudaRenderer\n");
    printf("Found %d CUDA devices\n", deviceCount);

    for (int i=0; i<deviceCount; i++) {
        cudaDeviceProp deviceProps;
        cudaGetDeviceProperties(&deviceProps, i);
        name = deviceProps.name;

        printf("Device %d: %s\n", i, deviceProps.name);
        printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
        printf("   Global mem: %.0f MB\n", static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
        printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
    }
    printf("---------------------------------------------------------\n");
    
    // By this time the scene should be loaded.  Now copy all the key
    // data structures into device memory so they are accessible to
    // CUDA kernels
    //
    // See the CUDA Programmer's Guide for descriptions of
    // cudaMalloc and cudaMemcpy

    checkCuda(cudaMalloc(&cudaDevicePosition, sizeof(float) * 3 * numCircles));
    checkCuda(cudaMalloc(&cudaDeviceVelocity, sizeof(float) * 3 * numCircles));
    checkCuda(cudaMalloc(&cudaDeviceColor, sizeof(float) * 3 * numCircles));
    checkCuda(cudaMalloc(&cudaDeviceRadius, sizeof(float) * numCircles));
    checkCuda(cudaMalloc(&cudaDeviceImageData, sizeof(float) * 4 * image->width * image->height));

    cudaMemcpy(cudaDevicePosition, position, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceVelocity, velocity, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceColor, color, sizeof(float) * 3 * numCircles, cudaMemcpyHostToDevice);
    cudaMemcpy(cudaDeviceRadius, radius, sizeof(float) * numCircles, cudaMemcpyHostToDevice);

    // Binning buffers.  The pair lists are sized on first render, once
    // the number of (tile, circle) overlaps is known.
    tilesX = (image->width + TILE_SIZE - 1) / TILE_SIZE;
    tilesY = (image->height + TILE_SIZE - 1) / TILE_SIZE;
    checkCuda(cudaMalloc(&cudaDeviceCircleOffsets, sizeof(int) * (numCircles + 1)));
    checkCuda(cudaMalloc(&cudaDeviceTileStart, sizeof(int) * (tilesX * tilesY + 1)));

    // Initialize parameters in constant memory.  We didn't talk about
    // constant memory in class, but the use of read-only constant
    // memory here is an optimization over just sticking these values
    // in device global memory.  NVIDIA GPUs have a few special tricks
    // for optimizing access to constant memory.  Using global memory
    // here would have worked just as well.  See the Programmer's
    // Guide for more information about constant memory.

    GlobalConstants params;
    params.sceneName = sceneName;
    params.numCircles = numCircles;
    params.imageWidth = image->width;
    params.imageHeight = image->height;
    params.position = cudaDevicePosition;
    params.velocity = cudaDeviceVelocity;
    params.color = cudaDeviceColor;
    params.radius = cudaDeviceRadius;
    params.imageData = cudaDeviceImageData;

    cudaMemcpyToSymbol(cuConstRendererParams, &params, sizeof(GlobalConstants));

    // also need to copy over the noise lookup tables, so we can
    // implement noise on the GPU
    int* permX;
    int* permY;
    float* value1D;
    getNoiseTables(&permX, &permY, &value1D);
    cudaMemcpyToSymbol(cuConstNoiseXPermutationTable, permX, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoiseYPermutationTable, permY, sizeof(int) * 256);
    cudaMemcpyToSymbol(cuConstNoise1DValueTable, value1D, sizeof(float) * 256);

    // last, copy over the color table that's used by the shading
    // function for circles in the snowflake demo

    float lookupTable[COLOR_MAP_SIZE][3] = {
        {1.f, 1.f, 1.f},
        {1.f, 1.f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, .9f, 1.f},
        {.8f, 0.8f, 1.f},
    };

    cudaMemcpyToSymbol(cuConstColorRamp, lookupTable, sizeof(float) * 3 * COLOR_MAP_SIZE);

}

// allocOutputImage --
//
// Allocate buffer the renderer will render into.  Check status of
// image first to avoid memory leak.
void
CudaRenderer::allocOutputImage(int width, int height) {

    if (image)
        delete image;
    image = new Image(width, height);
}

// clearImage --
//
// Clear's the renderer's target image.  The state of the image after
// the clear depends on the scene being rendered.
void
CudaRenderer::clearImage() {

    // 256 threads per block is a healthy number
    dim3 blockDim(16, 16, 1);
    dim3 gridDim(
        (image->width + blockDim.x - 1) / blockDim.x,
        (image->height + blockDim.y - 1) / blockDim.y);

    if (sceneName == SNOWFLAKES || sceneName == SNOWFLAKES_SINGLE_FRAME) {
        kernelClearImageSnowflake<<<gridDim, blockDim>>>();
    } else {
        kernelClearImage<<<gridDim, blockDim>>>(1.f, 1.f, 1.f, 1.f);
    }
    cudaDeviceSynchronize();
}

// advanceAnimation --
//
// Advance the simulation one time step.  Updates all circle positions
// and velocities
void
CudaRenderer::advanceAnimation() {
     // 256 threads per block is a healthy number
    dim3 blockDim(256, 1);
    dim3 gridDim((numCircles + blockDim.x - 1) / blockDim.x);

    // only the snowflake scene has animation
    if (sceneName == SNOWFLAKES) {
        kernelAdvanceSnowflake<<<gridDim, blockDim>>>();
    } else if (sceneName == BOUNCING_BALLS) {
        kernelAdvanceBouncingBalls<<<gridDim, blockDim>>>();
    } else if (sceneName == HYPNOSIS) {
        kernelAdvanceHypnosis<<<gridDim, blockDim>>>();
    } else if (sceneName == FIREWORKS) { 
        kernelAdvanceFireWorks<<<gridDim, blockDim>>>(); 
    }
    cudaDeviceSynchronize();
}

// reservePairs --
//
// Make room for at least `count` (tile, circle) pairs.  Grows with some
// headroom so animated scenes do not reallocate every frame.
void
CudaRenderer::reservePairs(int count) {
    if (count <= pairCapacity)
        return;

    checkCuda(cudaFree(cudaDevicePairTile));
    checkCuda(cudaFree(cudaDevicePairCircle));
    pairCapacity = count + count / 4;
    checkCuda(cudaMalloc(&cudaDevicePairTile, sizeof(int) * pairCapacity));
    checkCuda(cudaMalloc(&cudaDevicePairCircle, sizeof(int) * pairCapacity));
}

// binCircles --
//
// Build, for every tile, the list of circles that touch it, in circle
// input order.  On return the circles of tile t are
// pairCircle[tileStart[t] .. tileStart[t + 1]).  Returns the number of
// (tile, circle) pairs.
int
CudaRenderer::binCircles() {

    int blocks = (numCircles + BINNING_THREADS_PER_BLOCK - 1) / BINNING_THREADS_PER_BLOCK;

    // count, then scan the counts into each circle's output offset.  The
    // extra trailing element receives the total.
    checkCuda(cudaMemset(cudaDeviceCircleOffsets, 0, sizeof(int) * (numCircles + 1)));
    kernelCountTiles<<<blocks, BINNING_THREADS_PER_BLOCK>>>(cudaDeviceCircleOffsets);
    thrust::exclusive_scan(thrust::device, cudaDeviceCircleOffsets,
                           cudaDeviceCircleOffsets + numCircles + 1, cudaDeviceCircleOffsets);

    int total = 0;
    checkCuda(cudaMemcpy(&total, cudaDeviceCircleOffsets + numCircles, sizeof(int),
                         cudaMemcpyDeviceToHost));
    reservePairs(total);

    kernelEmitPairs<<<blocks, BINNING_THREADS_PER_BLOCK>>>(
        cudaDeviceCircleOffsets, tilesX, cudaDevicePairTile, cudaDevicePairCircle);

    // A stable sort groups the pairs by tile and keeps circle order
    // inside each tile, which is what makes blending order correct.
    thrust::stable_sort_by_key(thrust::device, cudaDevicePairTile,
                               cudaDevicePairTile + total, cudaDevicePairCircle);

    thrust::lower_bound(thrust::device, cudaDevicePairTile, cudaDevicePairTile + total,
                        thrust::counting_iterator<int>(0),
                        thrust::counting_iterator<int>(tilesX * tilesY + 1),
                        cudaDeviceTileStart);
    return total;
}

void
CudaRenderer::render() {

    if (numCircles <= DIRECT_RENDER_MAX_CIRCLES) {
        dim3 pixelBlock(16, 16);
        dim3 pixelGrid((image->width + pixelBlock.x - 1) / pixelBlock.x,
                       (image->height + pixelBlock.y - 1) / pixelBlock.y);
        kernelRenderPixels<<<pixelGrid, pixelBlock>>>();
        checkCuda(cudaDeviceSynchronize());
        return;
    }

    binCircles();

    dim3 blockDim(TILE_SIZE, TILE_SIZE);
    dim3 gridDim(tilesX, tilesY);

    kernelRenderTiles<<<gridDim, blockDim>>>(cudaDeviceTileStart, cudaDevicePairCircle);
    checkCuda(cudaDeviceSynchronize());
}
