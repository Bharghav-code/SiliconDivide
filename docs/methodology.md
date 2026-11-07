# Methodology

## Existing workflow

1. Build `benchmarks/gpu/cuda_benchmark.cu` with NVCC.
2. Run the benchmark from the repository root. It generates sequential float32 input for a 256 by 7000 matrix, executes the register-tiled kernel with 512 threads per block, reports CUDA event timing, and writes `input.bin` and `cuda_output.bin`.
3. Run `validation/validate.py` from the same directory. It compares the output with PyTorch softmax and checks finite values, nonnegativity, and row sums.

The validator prints PASS or FAIL; its original process exit behavior is unchanged.

TODO: Add repeated timing, warmup, profiling, additional workloads, and FPGA comparison methodology.
