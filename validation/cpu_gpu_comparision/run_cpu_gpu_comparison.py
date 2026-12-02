"""
CPU vs GPU softmax comparison: benchmark runner.
Date: 2026-12-02

For every file listed in validation/test_CPU_GPU/manifest.json (fp32 + fp64,
rows vary, cols fixed) this script:

  1. runs the compiled CUDA benchmark (cpu_gpu_memTransfer.cu), which times
     host->device and device->host cudaMemcpy, the register_softmax kernel,
     and the end-to-end GPU path (H2D + kernel + D2H), and saves the kernel
     output;
  2. times torch.softmax on the CPU using all cores, on the same data;
  3. checks the kernel output against the torch.softmax output (same dtype);
  4. saves this run's values to its own file in
     results/comparisons/cpu_gpu_plots/runs/
     (cpu_gpu_run_<YYYY-MM-DD_HHMMSS>_<pageable|pinned>_t<threads>.csv), then
  5. averages every saved run with the same setup (aggregate_cpu_gpu_runs.py)
     into cpu_gpu_results.csv and cpu_gpu_summary.md, which the plots read.

Run it several times to average out run-to-run noise; each run adds a file.

Throughput uses decimal units: GB/s = bytes / seconds / 1e9.

Build the CUDA binary first (from the repo root, inside WSL):
    mkdir -p build/gpu
    nvcc -O3 -std=c++17 -o build/gpu/cpu_gpu_memTransfer \
         validation/cpu_gpu_comparision/cpu_gpu_memTransfer.cu

Then:
    python validation/cpu_gpu_comparision/run_cpu_gpu_comparison.py
    python validation/cpu_gpu_comparision/run_cpu_gpu_comparison.py --pinned
"""

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from datetime import date, datetime
from pathlib import Path

import numpy as np
import torch

from aggregate_cpu_gpu_runs import CSV_FIELDS, RUNS_SUBDIR, aggregate, run_stem

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "validation" / "test_CPU_GPU"
DEFAULT_BINARY = REPO_ROOT / "build" / "gpu" / "cpu_gpu_memTransfer"
DEFAULT_KERNEL_OUT_DIR = REPO_ROOT / "build" / "cpu_gpu_outputs"
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "comparisons" / "cpu_gpu_plots"

NP_DTYPES = {"fp32": np.dtype("<f4"), "fp64": np.dtype("<f8")}



def gbps(n_bytes, ms):
    return n_bytes / (ms * 1e-3) / 1e9


def run_gpu(binary, input_path, output_path, entry, warmup, iters, pinned):
    cmd = [
        str(binary),
        str(input_path),
        str(output_path),
        str(entry["rows"]),
        str(entry["cols"]),
        entry["precision"],
        str(warmup),
        str(iters),
        "pinned" if pinned else "pageable",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        raise RuntimeError(f"CUDA benchmark failed: {' '.join(cmd)}")

    for line in result.stdout.splitlines():
        if line.startswith("RESULT_JSON "):
            return json.loads(line[len("RESULT_JSON "):])
    raise RuntimeError(f"No RESULT_JSON line in output of: {' '.join(cmd)}")


def time_cpu_softmax(x_np, warmup, iters):
    """Times torch.softmax(dim=1) on the CPU. Returns (samples_ms, output)."""
    x = torch.from_numpy(x_np)
    out = None
    for _ in range(warmup):
        out = torch.softmax(x, dim=1)
    samples = np.empty(iters)
    for i in range(iters):
        t0 = time.perf_counter()
        out = torch.softmax(x, dim=1)
        samples[i] = (time.perf_counter() - t0) * 1e3
    return samples, out.numpy()


def accuracy(kernel_out, reference):
    k = kernel_out.astype(np.float64)
    r = reference.astype(np.float64)
    finite = bool(np.isfinite(k).all())
    abs_err = np.abs(k - r)
    tiny = np.finfo(kernel_out.dtype).tiny
    rel_err = abs_err / np.maximum(np.abs(r), tiny)
    row_sum_dev = np.abs(k.sum(axis=1) - 1.0)
    return {
        "all_finite": finite,
        "max_abs_err": float(np.nanmax(abs_err)) if finite else float("nan"),
        "mean_abs_err": float(np.nanmean(abs_err)) if finite else float("nan"),
        "max_rel_err": float(np.nanmax(rel_err)) if finite else float("nan"),
        "max_row_sum_dev": float(np.nanmax(row_sum_dev)) if finite else float("nan"),
    }


def cpu_name():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def parse_args():
    p = argparse.ArgumentParser(description="CPU vs GPU softmax benchmark runner")
    p.add_argument("--binary", type=Path, default=DEFAULT_BINARY,
                   help="compiled cpu_gpu_memTransfer binary")
    p.add_argument("--data-dir", type=Path, default=DATA_DIR)
    p.add_argument("--kernel-out-dir", type=Path, default=DEFAULT_KERNEL_OUT_DIR,
                   help="where the kernel outputs (.bin) are written")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--no-aggregate", action="store_true",
                   help="only save this run; do not re-average the runs")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--threads", type=int, default=os.cpu_count(),
                   help="torch CPU threads (default: all logical cores)")
    p.add_argument("--pinned", action="store_true",
                   help="use cudaMallocHost (pinned) host buffers instead of "
                        "pageable memory")
    p.add_argument("--precision", choices=["fp32", "fp64"], action="append",
                   help="only run this precision (repeatable)")
    return p.parse_args()


def main():
    args = parse_args()

    if not args.binary.exists():
        sys.exit(
            f"CUDA binary not found: {args.binary}\nBuild it first:\n"
            "  mkdir -p build/gpu\n"
            "  nvcc -O3 -std=c++17 -o build/gpu/cpu_gpu_memTransfer "
            "validation/cpu_gpu_comparision/cpu_gpu_memTransfer.cu"
        )

    manifest_path = args.data_dir / "manifest.json"
    if not manifest_path.exists():
        sys.exit(f"{manifest_path} not found. Run validation/generate_CPU_GPU.py first.")
    manifest = json.loads(manifest_path.read_text())

    entries = manifest["files"]
    if args.precision:
        entries = [e for e in entries if e["precision"] in args.precision]
    entries = sorted(entries, key=lambda e: (e["precision"], e["rows"]))

    torch.set_num_threads(args.threads)
    args.kernel_out_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    run_date = date.today().isoformat()
    run_id = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    print(f"Run date     : {run_date}")
    print(f"CPU          : {cpu_name()}  (torch threads = {torch.get_num_threads()})")
    print(f"torch        : {torch.__version__}")
    print(f"Host memory  : {'pinned' if args.pinned else 'pageable'}")
    print(f"warmup/iters : {args.warmup}/{args.iters}\n")

    header = (f"{'case':<28}{'H2D GB/s':>10}{'D2H GB/s':>10}"
              f"{'kernel ms':>12}{'GPU e2e ms':>12}{'CPU ms':>10}{'max abs err':>14}")
    print(header)
    print("-" * len(header))

    rows_out = []
    gpu_device = ""
    for entry in entries:
        precision = entry["precision"]
        dtype = NP_DTYPES[precision]
        rows, cols = entry["rows"], entry["cols"]
        input_path = args.data_dir / entry["file"]
        kernel_out_path = args.kernel_out_dir / f"kernel_{precision}_r{rows}_c{cols}.bin"

        gpu = run_gpu(args.binary, input_path, kernel_out_path, entry,
                      args.warmup, args.iters, args.pinned)
        gpu_device = gpu["device"]

        x = np.fromfile(input_path, dtype=dtype).reshape(rows, cols)
        cpu_ms, reference = time_cpu_softmax(x, args.warmup, args.iters)

        kernel_out = np.fromfile(kernel_out_path, dtype=dtype).reshape(rows, cols)
        acc = accuracy(kernel_out, reference)

        h2d = np.asarray(gpu["h2d_ms"])
        d2h = np.asarray(gpu["d2h_ms"])
        ker = np.asarray(gpu["kernel_ms"])
        e2e = np.asarray(gpu["e2e_ms"])
        n_bytes = int(gpu["bytes"])

        row = {
            "run_date": run_date,
            "precision": precision,
            "rows": rows,
            "cols": cols,
            "elements": rows * cols,
            "bytes": n_bytes,
            "host_memory": gpu["host_memory"],
            "gpu_device": gpu_device,
            "cpu_threads": torch.get_num_threads(),
            "iters": args.iters,
            "h2d_ms_median": float(np.median(h2d)),
            "h2d_ms_std": float(np.std(h2d)),
            "d2h_ms_median": float(np.median(d2h)),
            "d2h_ms_std": float(np.std(d2h)),
            "h2d_gbps": gbps(n_bytes, np.median(h2d)),
            "d2h_gbps": gbps(n_bytes, np.median(d2h)),
            "kernel_ms_median": float(np.median(ker)),
            "kernel_ms_std": float(np.std(ker)),
            "gpu_e2e_ms_median": float(np.median(e2e)),
            "gpu_e2e_ms_std": float(np.std(e2e)),
            "cpu_softmax_ms_median": float(np.median(cpu_ms)),
            "cpu_softmax_ms_std": float(np.std(cpu_ms)),
            **acc,
        }
        rows_out.append(row)

        print(f"{precision + f' {rows}x{cols}':<28}"
              f"{row['h2d_gbps']:>10.2f}{row['d2h_gbps']:>10.2f}"
              f"{row['kernel_ms_median']:>12.4f}{row['gpu_e2e_ms_median']:>12.4f}"
              f"{row['cpu_softmax_ms_median']:>10.4f}{row['max_abs_err']:>14.3e}")

    host_memory = "pinned" if args.pinned else "pageable"
    runs_dir = args.results_dir / RUNS_SUBDIR
    runs_dir.mkdir(parents=True, exist_ok=True)
    stem = run_stem(run_id, host_memory, torch.get_num_threads())

    csv_path = runs_dir / f"{stem}.csv"
    with open(csv_path, "w", newline="") as f:
        f.write(f"# CPU vs GPU softmax comparison, run {run_id}\n")
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows_out)

    meta = {
        "run_date": run_date,
        "run_id": run_id,
        "script_date": "2026-12-02",
        "cpu": cpu_name(),
        "cpu_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "gpu_device": gpu_device,
        "host_memory": host_memory,
        "warmup": args.warmup,
        "iters": args.iters,
        "timing": "median of iters; GPU via cudaEvent, CPU via time.perf_counter",
        "throughput_units": "GB/s = bytes / s / 1e9",
        "accuracy_reference": "torch.softmax(dim=1) on CPU, same dtype as kernel",
    }
    meta_path = runs_dir / f"{stem}_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"\nWrote {csv_path}")
    print(f"Wrote {meta_path}\n")

    if not args.no_aggregate:
        aggregate(args.results_dir, host_memory, torch.get_num_threads())
    print("\nNext: python validation/cpu_gpu_comparision/plot_cpu_gpu_comparison.py")


if __name__ == "__main__":
    main()
