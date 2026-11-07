# GPU architecture

The existing kernel assigns one block to each row. Each thread caches up to 16 elements, participates in maximum and sum reductions, and writes normalized values. Reductions use warp shuffles and shared memory across warps.

- Kernel: `src/gpu/cuda/softmax/register_tiled.cu`
- Reductions: `src/gpu/cuda/reductions/`
- Launch and timing: `benchmarks/gpu/cuda_benchmark.cu`

TODO: Document the target GPU and future naive, vectorized, and Triton implementations.
