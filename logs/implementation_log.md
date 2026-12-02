# Implementation log

## Repository organization

- Split the existing CUDA source into reduction headers, a register-tiled kernel, and a benchmark entry point. Original function bodies are preserved.
- Moved the existing validator to `validation/validate.py` without changing its contents.
- Preserved the original Linux ELF executable at `build/gpu/softmax` and existing `.vscode/settings.json`.
- Added the requested directory scaffold. Missing implementations are marked TODO.

| Original path | Current location |
| --- | --- |
| `src/softmax_register_cached.cu` kernel | `src/gpu/cuda/softmax/register_tiled.cu` |
| Same file, maximum reductions | `src/gpu/cuda/reductions/max_reduction.cuh` |
| Same file, sum reductions | `src/gpu/cuda/reductions/sum_reduction.cuh` |
| Same file, `main()` and timing | `benchmarks/gpu/cuda_benchmark.cu` |
| `src/validate.py` | `validation/validate.py` |
| `src/softmax` | `build/gpu/softmax` |

## Verification suite (15 November 2026)

- `validation/generate_inputs.py` writes four float32 test inputs and a manifest into `validation/test_data/` (not committed; regenerate as needed).
- `validation/run_cases.cu` loads a saved input, runs `register_softmax`, and writes the output. It checks CUDA errors and pre-fills the output with NaN.
- `validation/validate_cases.py` runs the compiled runner on every case and compares the result with `torch.softmax`.

## CPU vs GPU comparison suite (2 December 2026)

- `validation/generate_CPU_GPU.py` writes the inputs for the CPU vs GPU
  comparison into `validation/test_CPU_GPU/`: 14 row counts (1, 2, 4, ...,
  8192) by 256 columns, each in fp32 (`32/`) and fp64 (`64/`), 28 files in all.
  Normal distribution, mean 0, standard deviation 4, seeded per shape with
  `default_rng([1234, rows, cols])`. The fp32 file is the fp64 sample cast
  down, so both precisions see the same values. `manifest.json` records shape,
  bytes, SHA-256 and value statistics for every file.
- `validation/cpu_gpu_comparision/` holds the comparison scripts:

| File | Role |
| --- | --- |
| `cpu_gpu_memTransfer.cu` | For one input file, times host-to-device and device-to-host `cudaMemcpy` (into `cudaMalloc` buffers), the kernel alone, and the end-to-end GPU path (H2D + kernel + D2H) with cudaEvents. Default: 10 warmup runs, 50 timed runs. Writes the kernel output, pre-filled with NaN before the launch. Templated, so one binary runs fp32 and fp64. Host memory is pageable by default, or pinned with an argument. |
| `run_cpu_gpu_comparison.py` | Runs the binary on every manifest file, times `torch.softmax(dim=1)` on the CPU with all logical cores, compares the kernel output with torch in the same dtype, and writes `cpu_gpu_results.csv` and `cpu_gpu_run_meta.json`. Throughput is bytes / median time / 1e9. |
| `plot_cpu_gpu_comparison.py` | Saves 11 graphs to `results/comparisons/cpu_gpu_plots/`: transfer time and throughput (fp32, fp64, fp32 vs fp64), softmax time against PyTorch CPU (fp32, fp64), and accuracy (fp32, fp64, fp32 vs fp64). The throughput graphs draw a theoretical line from channels × data rate × bus width / 1000, 25.6 GB/s by default. |
| `README.md` | Build and run steps, measurement notes. |

- Build: `nvcc -O3 -std=c++17 -o build/gpu/cpu_gpu_memTransfer validation/cpu_gpu_comparision/cpu_gpu_memTransfer.cu`
- First run completed under WSL2 the same day. Results are in
  `logs/experiment_log.md`.
- `plot_cpu_gpu_comparison.py` also saves line-plot versions, with data size
  on a log2 x axis: transfer time, throughput and softmax time (fp32, fp64,
  fp32 vs fp64), plus `softmax_speedup_line.png`. That graph shows CPU time
  divided by GPU time, kernel-only and end-to-end, with a line at 1 marking
  where the GPU starts to win. The fp32 vs fp64 transfer line plots use bytes
  moved on the x axis, so both precisions share one scale. The bar charts are
  unchanged.
- `validation/generate_inputs.py` (uncommitted) gained a `random_64` case
  that writes a float64 input into `validation/test_data/`. See
  `logs/known_issues.md`.
- Repeated runs (2 December 2026): `run_cpu_gpu_comparison.py` now saves each
  run to its own file,
  `results/comparisons/cpu_gpu_plots/runs/cpu_gpu_run_<date_time>_<pageable|pinned>_t<threads>.csv`
  plus a `_meta.json`, and no longer overwrites earlier runs. The new
  `aggregate_cpu_gpu_runs.py` averages all runs with the same setup (host
  memory, CPU threads, GPU) into `cpu_gpu_results.csv`, which the plots read,
  and `cpu_gpu_summary.md`, a readable table with speedups. Times are the mean
  of each run's median, with the standard deviation across runs. Throughput
  is bytes / mean time. The max errors are the worst run. The runner calls the
  aggregator after every run, and each graph's footer gives the number of
  runs averaged. The first run is archived as
  `runs/cpu_gpu_run_2026-12-02_071751_pageable_t12.csv`.

- Combining runs by median (2 December 2026, after 21 runs):
  `aggregate_cpu_gpu_runs.py` now combines runs with the median of the
  per-run medians by default. `--stat mean` gives the mean. The averaged CSV
  also carries `*_mean` columns, and `cpu_gpu_summary.md` has a "CPU mean"
  column. The reason: a few runs with CPU stalls pulled the mean far from a
  typical run.
- New graph: `softmax_time_fp32_vs_fp64_line.png` shows fp32 and fp64 softmax
  times side by side on one scale.
- `results/comparisons/Comparision.md` (2 December 2026) is the write-up of
  the comparison. It holds the key results, the fp32 vs fp64 line graphs,
  the throughput question, and the comparison-specific known issues (moved
  out of `logs/known_issues.md`).
