# Known issues

- Naive CUDA, vectorized CUDA, Triton, FPGA, and comparative implementations are scaffolds.
- The existing benchmark and validator use fixed dimensions of 256 rows by 7000 columns. The JSON configuration documents those values; the existing programs do not read it.
- The register-tiled kernel covers at most 16 values per thread. With the current 512-thread launch, the maximum covered row width is 8192.
- The existing full-warp shuffle reductions require complete warps; the current 512-thread launch satisfies that condition.
- The existing benchmark does not check CUDA API or kernel launch errors, and measures a single launch without warmup. Its timer reported 24 µs for a launch that Nsight Compute measured at 75.71 µs, so its timings are not trusted until it is rewritten.
- The verification cases compare against PyTorch's float32 softmax, not a float64 reference.
- `build/gpu/softmax` is a preserved Linux ELF binary. Rebuild from source for the target environment.
- A project license has not been selected.
- The uncommitted `random_64` case in `validation/generate_inputs.py` writes
  float64 data, but `validation/run_cases.cu` and
  `validation/validate_cases.py` (the fp32 distribution suite) read float32. `run_cases` reads the first
  half of the file as floats, and `validate_cases.py` reports a size mismatch
  and FAIL for that case. The same file also has a stray `print(OUT_DIR)` at
  import time.
- Issues specific to the CPU vs GPU comparison (the fp64 `expf` limitation,
  CPU timing noise, short-row kernel bandwidth, the fixed 512-thread launch in
  the benchmark, the meaning of the 25.6 GB/s line, the empty placeholder
  file) are listed in `results/comparisons/Comparision.md`.
