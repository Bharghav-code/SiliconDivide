# Known issues

- Naive CUDA, vectorized CUDA, Triton, FPGA, and comparative implementations are scaffolds.
- The existing benchmark and validator use fixed dimensions of 256 rows by 7000 columns. The JSON configuration documents those values; the existing programs do not read it.
- The register-tiled kernel covers at most 16 values per thread. With the current 512-thread launch, the maximum covered row width is 8192.
- The existing full-warp shuffle reductions require complete warps; the current 512-thread launch satisfies that condition.
- The existing benchmark does not check CUDA API or kernel launch errors, and measures a single launch without warmup.
- `build/gpu/softmax` is a preserved Linux ELF binary. Rebuild from source for the target environment.
- A project license has not been selected.
