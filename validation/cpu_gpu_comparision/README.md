# CPU vs GPU softmax comparison

Date: 2026-12-02

Benchmarks the `register_softmax` CUDA kernel against PyTorch's CPU softmax
on the inputs in `validation/test_CPU_GPU/` (fp32 and fp64, rows 1 to 8192,
cols 256).

| File | What it does |
|---|---|
| `cpu_gpu_memTransfer.cu` | For one input file: times H2D and D2H `cudaMemcpy` (into `cudaMalloc` buffers), the kernel alone, and the full GPU path (H2D + kernel + D2H) with cudaEvents. Saves the kernel output. |
| `run_cpu_gpu_comparison.py` | Calls the CUDA binary for every file in the manifest, times `torch.softmax` on the CPU (all cores), checks kernel accuracy against torch, saves the run to its own file in `runs/`, then re-averages all runs. |
| `aggregate_cpu_gpu_runs.py` | Averages every saved run with the same setup (host memory, CPU threads, GPU) into `cpu_gpu_results.csv` and `cpu_gpu_summary.md`. Called by the runner, or run by hand. |
| `plot_cpu_gpu_comparison.py` | Reads the CSV and saves all graphs. |

## Run (inside WSL, from the repo root)

```bash
mkdir -p build/gpu
```

```bash
nvcc -O3 -std=c++17 -o build/gpu/cpu_gpu_memTransfer validation/cpu_gpu_comparision/cpu_gpu_memTransfer.cu
```

```bash
python validation/cpu_gpu_comparision/run_cpu_gpu_comparison.py
```

```bash
python validation/cpu_gpu_comparision/plot_cpu_gpu_comparison.py
```

Run the runner several times to get a steadier average. Each run adds a file
to `runs/` and the averaged values and summary are updated. Re-plot after the
last run.

To average a different setup by hand (for example the pinned runs):

```bash
python validation/cpu_gpu_comparision/aggregate_cpu_gpu_runs.py --host-memory pinned
```

Runner options: `--pinned` (use `cudaMallocHost` host buffers instead of
pageable memory), `--warmup N`, `--iters N` (defaults 10 / 50),
`--threads N` (default: all logical cores), `--precision fp32|fp64`,
`--no-aggregate` (save the run without re-averaging).

Plot options for the theoretical line:
`--channels`, `--data-rate` (MT/s), `--bus-width` (bytes per channel).
Theoretical = channels × data rate × bus width / 1000; the defaults
(1 × 3200 × 8) give 25.6 GB/s.

## Output: `results/comparisons/cpu_gpu_plots/`

- `runs/cpu_gpu_run_<date_time>_<pageable|pinned>_t<threads>.csv` and
  `..._meta.json`: the values from one run, kept as they were measured
- `cpu_gpu_results.csv`: all runs with the same setup combined, one row per
  (precision, matrix size), with `n_runs`. Times are the median of each run's
  median by default (`aggregate_cpu_gpu_runs.py --stat mean` for the mean).
  The mean is always in the `*_mean` columns. `*_std` is the spread across
  runs (or within the run when there is only one). Throughput is bytes /
  combined time. The max errors are the worst run.
- `cpu_gpu_summary.md`: the averaged values as readable tables, including
  CPU/GPU speedups
- `cpu_gpu_run_meta.json`: CPU, GPU, torch version, thread count, run dates,
  number of runs averaged
- `transfer_time_fp32.png`, `transfer_time_fp64.png`, `transfer_time_fp32_vs_fp64.png`
- `throughput_fp32.png`, `throughput_fp64.png`, `throughput_fp32_vs_fp64.png`
- `softmax_time_fp32.png`, `softmax_time_fp64.png`
- `accuracy_fp32.png`, `accuracy_fp64.png`, `accuracy_fp32_vs_fp64.png`
- `softmax_time_fp32_vs_fp64_line.png`: fp32 and fp64 softmax times side by side
- Line-plot versions, with data size on the x axis: `*_line.png` for transfer
  time, throughput and softmax time, plus `softmax_speedup_line.png`
  (CPU time / GPU time; above 1 the GPU wins)

Kernel outputs (`.bin`) go to `build/cpu_gpu_outputs/`, which git ignores.

## Measurement notes

- Every timing is the median of `iters` runs after `warmup` untimed runs.
- GPU timings use cudaEvents. CPU timings use `time.perf_counter`.
- Throughput = bytes / median time / 1e9 (decimal GB/s, the same unit as
  the 25.6 GB/s line). Small transfers are dominated by fixed latency, so
  their throughput is far below the line. That is expected.
- Accuracy is the kernel output compared with `torch.softmax(dim=1)` on the CPU
  in the same dtype. The plots also mark each dtype's machine epsilon.

The write-up of the results, with the main graphs, is
`results/comparisons/Comparision.md`.
