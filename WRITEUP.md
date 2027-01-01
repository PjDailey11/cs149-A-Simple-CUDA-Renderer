# CS149 Assignment 3: CUDA Circle Renderer

Self-study solution to [Stanford CS149 Assignment 3](README.md): SAXPY, prefix sum, `find_repeats`, and a tiled circle renderer.

## Test machine

All numbers here were measured on my own machine, not the course's AWS T4, so compare them with the reference binaries run on the same machine and not with the tables in the handout.

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3060 Ti (38 SMs, 8 GB, compute capability 8.6, PCIe 4.0 x16) |
| CPU | Intel Core i5-12400 |
| Toolkit | CUDA 13.5, g++ 16 |

The shipped reference binaries (`render_ref_x86`, `cudaScan_ref_x86`) link against `libcudart.so.12` and `libglut.so.3.12`. To run them here I put the CUDA 12.9 runtime library and a `libglut` symlink in a local directory and pointed `LD_LIBRARY_PATH` at it.

## Build and run

```sh
cd saxpy  && make && ./cudaSaxpy
cd scan   && make && ./checker.py scan && ./checker.py find_repeats
cd render && make && ./checker.py
```

The Makefiles find the toolkit from the location of `nvcc`. Override with `make CUDA_HOME=/path`. The renderer's tile size can be changed with `make NVCCFLAGS="-O3 -m64 -DTILE_SIZE=32"` after `make clean`.

## Part 1: SAXPY

N = 100 million floats.

| Measurement | Time | Rate |
|---|---|---|
| Serial CPU loop (`g++ -O3`, best of 5) | 50.6 ms | 22.1 GB/s |
| GPU, including both copies in and one copy out | 148 to 198 ms | 5.7 to 7.5 GB/s |
| GPU, kernel only (steady state) | about 3.0 ms | about 370 GB/s |

**Compared with the CPU.** The kernel alone is about 17 times faster than the serial loop, but the whole GPU path is 3 to 4 times slower than it.

**Why the two GPU timers differ.** SAXPY does very little arithmetic per byte, so transfer dominates. The kernel rate is close to, and below, the card's 448 GB/s memory bandwidth. The end to end rate is far below what PCIe 4.0 x16 can carry. The host arrays are pageable, which forces the driver to stage each copy, and that is the likely cause; I did not measure pinned memory. The first kernel launch after start was much slower (about 45 ms in one run).

## Part 2: Scan and find_repeats

**Exclusive scan** is the upsweep and downsweep algorithm, in place. Each level is one kernel launch with exactly one useful thread per inner loop iteration, so total work is O(N) over O(log N) launches. Launches on one stream execute in order, so no explicit synchronization is needed between levels.

**find_repeats** is flag, scan, scatter. Flag `A[i] == A[i+1]`, scan the flags so each hit gets a unique output slot, then write each index to its slot. The last flag is always 0, so the last scanned value is the count. One temporary int array.

Times in ms from `checker.py`, on random input:

| Elements | scan (ref) | scan (mine) | find_repeats (ref) | find_repeats (mine) |
|---|---|---|---|---|
| 1,000,000 | 0.491 | 0.317 | 0.726 | 0.380 |
| 10,000,000 | 4.724 | 3.796 | 6.951 | 4.163 |
| 20,000,000 | 8.921 | 7.488 | 11.947 | 8.232 |
| 40,000,000 | 17.182 | 15.883 | 21.294 | 16.555 |

Both score 5.0 / 5.0.

## Part 3: Circle renderer

### The problem

The starter launches one thread per circle. Two threads can read, blend and write the same pixel at once (atomicity), and circles are blended in whatever order threads happen to run (ordering). Blending is not commutative, so both matter.

### Approach: parallelize over pixels

If one thread owns a pixel and applies that pixel's circles sequentially in input order, both requirements hold by construction. No locks, atomics or critical sections are needed, and the colour stays in a register until one final write.

The first correct version did exactly this, testing every circle at every pixel: O(pixels x circles). It passes, but it is too slow on large scenes. Render time in ms, 1024 x 1024, best of 3:

| rgb | pattern | rand10k | biglittle | snowsingle | rand100k |
|---|---|---|---|---|---|
| 0.09 | 3.52 | 34.8 | 34.7 | 308 | 335 |

I did not time `rand1M` or `micro2M` with this version.

### Tiling

The fix is to give each pixel a short list of circles that can actually reach it. The screen is cut into 16 x 16 tiles and binning runs on the GPU each frame:

1. **Count.** One thread per circle counts the tiles it touches, walking its bounding box and applying `circleInBox`.
2. **Scan.** An exclusive scan of the counts gives each circle its offset in a pair list, and the total.
3. **Emit.** One thread per circle writes its `(tile, circle)` pairs at that offset. The list is now in circle order.
4. **Sort.** A stable sort by tile groups the pairs. Stability keeps circle order inside each tile. This is the step correct blending depends on.
5. **Find ranges.** A vectorized `lower_bound` gives the start of each tile's range.

Then one thread block renders one tile, one thread per pixel, looping over only that tile's range.

Scenes with 16 circles or fewer skip binning and use the per-pixel kernel, because building the lists costs more than it saves.

**Synchronization.** Only between phases: kernel launches and Thrust calls execute in order on the stream. Nothing synchronizes between threads inside a kernel.

**Cost.** For N circles, P pairs and B tiles: counting and emitting are O(N + candidate tiles), the scan O(N), the radix sort O(P), range finding O(B log P), and shading O(256 x P) in the worst case.

**Memory.** Besides the circle data and image, binning keeps N + 1 offsets, B + 1 tile starts and two ints per pair. The pair buffers grow only when a frame needs more, with 25% headroom. The sort also allocates temporary storage inside Thrust.

### Where the time goes

1024 x 1024, fastest-shading run of 5, ms, binning always on:

| Scene | Circles | Pairs | Binning | Shading |
|---|---|---|---|---|
| rgb | 3 | 3,712 | 0.16 | 0.04 |
| pattern | 1,217 | 10,176 | 0.40 | 0.09 |
| snowsingle | 100,000 | 127,804 | 0.30 | 0.35 |
| rand10k | 10,000 | 467,351 | 0.38 | 0.87 |
| micro2M | 2,000,000 | 2,529,961 | 0.95 | 4.90 |
| rand1M | 1,000,000 | 5,572,113 | 1.63 | 10.07 |
| rand100k | 100,000 | 4,684,290 | 1.87 | 8.60 |
| biglittle | 10,000 | 6,234,933 | 2.43 | 11.69 |

On small scenes binning is a fixed overhead that dominates. On large ones shading dominates, and it follows the pair count more closely than the circle count.

### Tile size

Best of 5 render time in ms at 1024 x 1024, binning always on:

| Scene | 8 px | 16 px | 32 px |
|---|---|---|---|
| rgb | 0.51 | 0.26 | 0.23 |
| rand10k | 1.89 | 1.46 | 2.21 |
| rand100k | 16.74 | 11.50 | 18.91 |
| pattern | 0.38 | 0.34 | 0.28 |
| snowsingle | 0.87 | 1.24 | 0.93 |
| biglittle | 24.25 | 15.98 | 20.12 |
| rand1M | 16.75 | 14.19 | 30.42 |
| micro2M | 6.38 | 7.71 | 26.34 |

Small tiles cull better but produce more pairs and more bins. Large tiles make every pixel test circles that miss it. 16 is best or close on most scenes.

### Scores

`./checker.py`, times in ms:

| Scene | Reference | Mine | Score |
|---|---|---|---|
| rgb | 0.173 | 0.179 | 9 / 9 |
| rand10k | 2.390 | 1.378 | 9 / 9 |
| rand100k | 23.427 | 10.535 | 9 / 9 |
| pattern | 0.285 | 0.384 | 8 / 9 |
| snowsingle | 14.605 | 0.723 | 9 / 9 |
| biglittle | 13.034 | 14.578 | 9 / 9 |
| rand1M | 136.493 | 12.010 | 9 / 9 |
| micro2M | 260.796 | 5.794 | 9 / 9 |
| **Total** | | | **71 / 72** |

`pattern` misses the 1.2x threshold. It has few pairs, so the fixed cost of binning is most of its frame time. The sub-millisecond scenes also vary noticeably between runs.

### Correctness testing

`./render -c` on every scene at sizes 256, 512, 768, 1024 and 1280, animated scenes over 4 frames, plus 2048 for `rand1M` and `micro2M`.

### Problems found along the way

- **Wrong pixels at 768 only.** I had computed pixel centres as `(x + 0.5) / width`. The reference multiplies by `1 / width`. The two agree for power-of-two sizes and can differ in the last bit otherwise, which flips the inside test for pixels on a circle's edge. `micro2M`, a regular grid of circles, showed it.
- **Heap corruption after adding members to `CudaRenderer`.** The Makefile did not track headers, so `main.o` still used the old object size. The Makefile now lists headers as prerequisites.
- **`par_nosync` Thrust policy.** Tried to cut binning overhead. It was slower on every scene I timed, so I kept the synchronous policy.

### Not tried

Blending front to back with early exit once a pixel is effectively opaque, two-level binning, and pinned host memory for the image copy.
