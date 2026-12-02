"""
CPU vs GPU softmax comparison: average repeated runs.
Date: 2026-12-02

Every run of run_cpu_gpu_comparison.py saves its values to its own file:

    results/comparisons/cpu_gpu_plots/runs/
        cpu_gpu_run_<YYYY-MM-DD_HHMMSS>_<pageable|pinned>_t<threads>.csv
        cpu_gpu_run_<...>_meta.json

This script averages those runs and writes:

    results/comparisons/cpu_gpu_plots/cpu_gpu_results.csv   (read by the plots)
    results/comparisons/cpu_gpu_plots/cpu_gpu_summary.md    (readable table)
    results/comparisons/cpu_gpu_plots/cpu_gpu_run_meta.json

Only runs with the same setup are averaged together: the same host memory
mode, CPU thread count and GPU. By default that setup is the one of the most
recent run; pick another with --host-memory / --threads.

How the values are combined, per (precision, rows, cols):
  * times:      the MEDIAN of the per-run medians by default (--stat median),
                or their mean (--stat mean). *_std = standard deviation of
                the per-run medians (run-to-run spread). *_mean always holds
                the mean, so both are in the CSV. With a single run, *_std is
                that run's own spread over its timed iterations.
                Median is the default because a few runs where the CPU
                stalled (up to ~17 ms against a typical ~0.01 ms) pull the
                mean far away from a typical run.
  * throughput: bytes / combined time, so time and throughput graphs agree.
  * accuracy:   worst case across runs for the max errors, mean for the mean
                error; all_finite only if every run was finite.

run_cpu_gpu_comparison.py calls this automatically after each run. Run it by
hand to re-average or to switch setup:
    python validation/cpu_gpu_comparision/aggregate_cpu_gpu_runs.py
    python validation/cpu_gpu_comparision/aggregate_cpu_gpu_runs.py --host-memory pinned
"""

import argparse
import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np

SCRIPT_DATE = "2026-12-02"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "comparisons" / "cpu_gpu_plots"
RUNS_SUBDIR = "runs"
RUN_PREFIX = "cpu_gpu_run_"
AVERAGED_CSV = "cpu_gpu_results.csv"
SUMMARY_MD = "cpu_gpu_summary.md"
META_NAME = "cpu_gpu_run_meta.json"

# Columns of a single run's CSV (written by run_cpu_gpu_comparison.py).
CSV_FIELDS = [
    "run_date",
    "precision",
    "rows",
    "cols",
    "elements",
    "bytes",
    "host_memory",
    "gpu_device",
    "cpu_threads",
    "iters",
    # transfers
    "h2d_ms_median",
    "h2d_ms_std",
    "d2h_ms_median",
    "d2h_ms_std",
    "h2d_gbps",
    "d2h_gbps",
    # softmax
    "kernel_ms_median",
    "kernel_ms_std",
    "gpu_e2e_ms_median",
    "gpu_e2e_ms_std",
    "cpu_softmax_ms_median",
    "cpu_softmax_ms_std",
    # accuracy (kernel vs torch.softmax, same dtype)
    "all_finite",
    "max_abs_err",
    "mean_abs_err",
    "max_rel_err",
    "max_row_sum_dev",
]

TIME_KEYS = ["h2d_ms", "d2h_ms", "kernel_ms", "gpu_e2e_ms", "cpu_softmax_ms"]

# The averaged CSV has the same columns, plus the mean of each time across
# runs and the number of runs behind each row. The *_median columns hold the
# combined value chosen by --stat.
AVERAGED_FIELDS = CSV_FIELDS + [f"{k}_mean" for k in TIME_KEYS] + ["n_runs"]
STATS = ("median", "mean")
INT_FIELDS = {"rows", "cols", "elements", "bytes", "cpu_threads", "iters", "n_runs"}
STR_FIELDS = {"run_date", "precision", "host_memory", "gpu_device", "all_finite"}


def run_stem(run_id, host_memory, threads):
    return f"{RUN_PREFIX}{run_id}_{host_memory}_t{threads}"


def read_csv(path):
    with open(path, newline="") as f:
        lines = [line for line in f if not line.startswith("#")]
    records = []
    for raw in csv.DictReader(lines):
        rec = {}
        for k, v in raw.items():
            if k in INT_FIELDS:
                rec[k] = int(v)
            elif k in STR_FIELDS:
                rec[k] = v
            else:
                rec[k] = float(v)
        records.append(rec)
    return records


def setup_of(records):
    first = records[0]
    return (first["host_memory"], first["cpu_threads"], first["gpu_device"])


def combine(group, stat="median"):
    """Combine one (precision, rows, cols) across runs."""
    first = group[0]
    n = len(group)
    out = {k: first[k] for k in ("precision", "rows", "cols", "elements", "bytes",
                                 "host_memory", "gpu_device", "cpu_threads")}
    dates = sorted({r["run_date"] for r in group})
    out["run_date"] = dates[0] if len(dates) == 1 else f"{dates[0]}..{dates[-1]}"
    out["iters"] = min(r["iters"] for r in group)
    out["n_runs"] = n

    for key in TIME_KEYS:
        medians = np.array([r[f"{key}_median"] for r in group])
        out[f"{key}_mean"] = float(medians.mean())
        out[f"{key}_median"] = float(np.median(medians) if stat == "median"
                                     else medians.mean())
        out[f"{key}_std"] = (float(medians.std(ddof=1)) if n > 1
                             else float(first[f"{key}_std"]))

    out["h2d_gbps"] = out["bytes"] / (out["h2d_ms_median"] * 1e-3) / 1e9
    out["d2h_gbps"] = out["bytes"] / (out["d2h_ms_median"] * 1e-3) / 1e9

    out["all_finite"] = str(all(r["all_finite"] == "True" for r in group))
    out["max_abs_err"] = max(r["max_abs_err"] for r in group)
    out["mean_abs_err"] = float(np.mean([r["mean_abs_err"] for r in group]))
    out["max_rel_err"] = max(r["max_rel_err"] for r in group)
    out["max_row_sum_dev"] = max(r["max_row_sum_dev"] for r in group)
    return out


def human_bytes(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:g} {unit}" if unit == "B" else f"{n:.3g} {unit}"
        n /= 1024


def fmt_time(rec, key):
    mean = rec[f"{key}_median"]
    if rec["n_runs"] > 1:
        return f"{mean:.4f} ± {rec[f'{key}_std']:.4f}"
    return f"{mean:.4f}"


def write_summary(path, averaged, setup, run_ids, run_dates, stat):
    host_memory, threads, gpu = setup
    n = len(run_ids)
    lines = [
        "# CPU vs GPU softmax comparison: combined values",
        "",
        f"Generated {date.today().isoformat()} by "
        f"`aggregate_cpu_gpu_runs.py` (script date {SCRIPT_DATE}).",
        "",
        f"- Runs averaged: {n} ({', '.join(run_ids)})",
        f"- Run dates: {', '.join(run_dates)}",
        f"- GPU: {gpu}",
        f"- Host memory: {host_memory}",
        f"- PyTorch CPU threads: {threads}",
        f"- Times are the {stat} of each run's median"
        + (", ± the standard deviation across runs." if n > 1 else "."),
        "- CPU mean (ms) is the mean across runs, shown so you can see how far "
        "a few slow CPU runs pull it from the median.",
        f"- Throughput = bytes / {stat} time / 1e9 (GB/s).",
        "- Speedup = CPU time / GPU time. Above 1 the GPU is faster.",
        "",
    ]
    header = ("| Rows × cols | Size | H2D (ms) | D2H (ms) | H2D (GB/s) | D2H (GB/s) "
              "| Kernel (ms) | GPU end-to-end (ms) | PyTorch CPU (ms) | CPU mean (ms) "
              "| Kernel speedup | End-to-end speedup | Max abs err | Max rel err |")
    rule = "| " + " | ".join(["---"] * 14) + " |"
    for precision in ("fp32", "fp64"):
        recs = sorted((r for r in averaged if r["precision"] == precision),
                      key=lambda r: r["rows"])
        if not recs:
            continue
        lines += [f"## {precision}", "", header, rule]
        for r in recs:
            cpu = r["cpu_softmax_ms_median"]
            lines.append(
                f"| {r['rows']} × {r['cols']} | {human_bytes(r['bytes'])} "
                f"| {fmt_time(r, 'h2d_ms')} | {fmt_time(r, 'd2h_ms')} "
                f"| {r['h2d_gbps']:.2f} | {r['d2h_gbps']:.2f} "
                f"| {fmt_time(r, 'kernel_ms')} | {fmt_time(r, 'gpu_e2e_ms')} "
                f"| {fmt_time(r, 'cpu_softmax_ms')} "
                f"| {r['cpu_softmax_ms_mean']:.4f} "
                f"| {cpu / r['kernel_ms_median']:.2f} "
                f"| {cpu / r['gpu_e2e_ms_median']:.2f} "
                f"| {r['max_abs_err']:.2e} | {r['max_rel_err']:.2e} |"
            )
        lines.append("")
    path.write_text("\n".join(lines))


def aggregate(results_dir=DEFAULT_RESULTS_DIR, host_memory=None, threads=None,
              stat="median"):
    results_dir = Path(results_dir)
    runs_dir = results_dir / RUNS_SUBDIR
    run_files = sorted(runs_dir.glob(f"{RUN_PREFIX}*.csv"))
    if not run_files:
        raise SystemExit(f"No run files in {runs_dir}. Run run_cpu_gpu_comparison.py first.")

    runs = [(path, read_csv(path)) for path in run_files]
    runs = [(path, recs) for path, recs in runs if recs]

    # Default setup: that of the most recent run (files sort by timestamp).
    latest_mem, latest_threads, latest_gpu = setup_of(runs[-1][1])
    want = (host_memory or latest_mem,
            threads if threads is not None else latest_threads,
            latest_gpu)

    selected, skipped = [], []
    for path, recs in runs:
        (selected if setup_of(recs) == want else skipped).append((path, recs))
    if not selected:
        raise SystemExit(f"No runs match host memory={want[0]}, threads={want[1]}, "
                         f"GPU={want[2]}.")

    groups = defaultdict(list)
    for _, recs in selected:
        for r in recs:
            groups[(r["precision"], r["rows"], r["cols"])].append(r)
    averaged = [combine(groups[k], stat) for k in sorted(groups)]

    run_ids = [p.stem[len(RUN_PREFIX):] for p, _ in selected]
    run_dates = sorted({r["run_date"] for _, recs in selected for r in recs})

    csv_path = results_dir / AVERAGED_CSV
    with open(csv_path, "w", newline="") as f:
        f.write(f"# CPU vs GPU softmax comparison: {stat} of {len(selected)} run(s) "
                f"({', '.join(run_ids)}); host memory {want[0]}, "
                f"{want[1]} CPU threads; generated {date.today().isoformat()}\n")
        writer = csv.DictWriter(f, fieldnames=AVERAGED_FIELDS)
        writer.writeheader()
        writer.writerows(averaged)

    latest_meta_path = selected[-1][0].with_name(selected[-1][0].stem + "_meta.json")
    meta = (json.loads(latest_meta_path.read_text())
            if latest_meta_path.exists() else {})
    meta.update({
        "run_date": run_dates[0] if len(run_dates) == 1
        else f"{run_dates[0]}..{run_dates[-1]}",
        "n_runs": len(selected),
        "run_ids": run_ids,
        "host_memory": want[0],
        "cpu_threads": want[1],
        "gpu_device": want[2],
        "stat": stat,
        "averaging": f"times = {stat} of per-run medians (*_mean = mean), "
                     "*_std = std across runs; throughput = bytes / combined "
                     "time; max errors = worst run",
        "aggregate_script_date": SCRIPT_DATE,
    })
    meta_path = results_dir / META_NAME
    meta_path.write_text(json.dumps(meta, indent=2))

    summary_path = results_dir / SUMMARY_MD
    write_summary(summary_path, averaged, want, run_ids, run_dates, stat)

    print(f"Combined ({stat}) {len(selected)} run(s) with host memory={want[0]}, "
          f"threads={want[1]}:")
    for run_id in run_ids:
        print(f"  {run_id}")
    if skipped:
        print(f"Skipped {len(skipped)} run(s) with a different setup:")
        for path, _ in skipped:
            print(f"  {path.stem[len(RUN_PREFIX):]}")
    print(f"Wrote {csv_path}")
    print(f"Wrote {summary_path}")
    print(f"Wrote {meta_path}")
    return csv_path


def parse_args():
    p = argparse.ArgumentParser(description="Average CPU vs GPU comparison runs")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    p.add_argument("--host-memory", choices=["pageable", "pinned"],
                   help="only average runs with this host memory mode "
                        "(default: that of the most recent run)")
    p.add_argument("--threads", type=int,
                   help="only average runs with this many CPU threads "
                        "(default: that of the most recent run)")
    p.add_argument("--stat", choices=STATS, default="median",
                   help="how to combine the per-run medians (default: median)")
    return p.parse_args()


def main():
    args = parse_args()
    aggregate(args.results_dir, args.host_memory, args.threads, args.stat)


if __name__ == "__main__":
    main()
