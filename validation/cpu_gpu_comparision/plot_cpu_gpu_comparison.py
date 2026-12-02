"""
CPU vs GPU softmax comparison: plots.
Date: 2026-12-02

Reads cpu_gpu_results.csv (the average of all saved runs, written by
aggregate_cpu_gpu_runs.py) and saves these graphs to
results/comparisons/cpu_gpu_plots/. The footer of every graph says how many
runs were averaged:

  Transfer time (x = time, y = matrix size with dimensions as subscript)
    transfer_time_fp32.png             H2D vs D2H, fp32
    transfer_time_fp64.png             H2D vs D2H, fp64
    transfer_time_fp32_vs_fp64.png     fp32 vs fp64 (H2D panel, D2H panel)

  Transfer throughput (x = GB/s, dashed line = theoretical bandwidth)
    throughput_fp32.png
    throughput_fp64.png
    throughput_fp32_vs_fp64.png

  Softmax time: PyTorch CPU (all cores) vs register_softmax kernel
    softmax_time_fp32.png
    softmax_time_fp64.png

  Numerical accuracy: kernel vs torch.softmax as the matrix grows
    accuracy_fp32.png
    accuracy_fp64.png
    accuracy_fp32_vs_fp64.png

  Line plots (x = data size on a log2 axis, same data as the bar charts)
    transfer_time_fp32_line.png, transfer_time_fp64_line.png
    transfer_time_fp32_vs_fp64_line.png   x = bytes moved, so the curves
                                          overlap where time depends only
                                          on bytes, not on dtype
    throughput_fp32_line.png, throughput_fp64_line.png
    throughput_fp32_vs_fp64_line.png
    softmax_time_fp32_line.png, softmax_time_fp64_line.png
    softmax_time_fp32_vs_fp64_line.png    fp32 and fp64 panels, same scale
    softmax_speedup_line.png              CPU time / GPU time, kernel-only
                                          and end-to-end; above 1 = GPU
                                          faster, below 1 = CPU faster

Note on fp64 accuracy: register_softmax calls expf() even when T = double,
so exp() is evaluated in single precision and the fp64 kernel's error stays
near fp32 level instead of approaching fp64 machine epsilon. fp64 is kept as
a comparison point for fp32 for now; the accuracy graphs say this on the plot.

Theoretical bandwidth = channels * effective data rate (MT/s) * bus width
(bytes) / 1000  ->  default 1 * 3200 * 8 / 1000 = 25.6 GB/s.

Usage (from the repo root):
    python validation/cpu_gpu_comparision/plot_cpu_gpu_comparison.py
    python validation/cpu_gpu_comparision/plot_cpu_gpu_comparison.py \
        --channels 2 --data-rate 1600 --bus-width 8
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SCRIPT_DATE = "2026-12-02"

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS_DIR = REPO_ROOT / "results" / "comparisons" / "cpu_gpu_plots"
DEFAULT_CSV_NAME = "cpu_gpu_results.csv"

# Categorical slots 1-3 of the validated reference palette (light mode).
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SURFACE = "#fcfcfb"
REF_LINE = "#52514e"

MACHINE_EPS = {"fp32": float(np.finfo(np.float32).eps),
               "fp64": float(np.finfo(np.float64).eps)}

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "axes.titlecolor": TEXT,
    "axes.titlesize": 13,
    "axes.titleweight": "semibold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
    "legend.fontsize": 9.5,
    "font.size": 10,
    "figure.constrained_layout.use": True,
})


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
INT_FIELDS = {"rows", "cols", "elements", "bytes", "cpu_threads", "iters", "n_runs"}
STR_FIELDS = {"run_date", "precision", "host_memory", "gpu_device", "all_finite"}


def load_csv(path):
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


def by_precision(records, precision):
    return sorted((r for r in records if r["precision"] == precision),
                  key=lambda r: r["rows"])


def human_bytes(n):
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:g} {unit}" if unit == "B" else f"{n:.3g} {unit}"
        n /= 1024


def mathtext_escape(text):
    return text.replace(" ", r"\ ")


def size_label(rec):
    """'8 MiB' with the matrix dimensions as a subscript."""
    return (f"{human_bytes(rec['bytes'])}"
            rf"$_{{{rec['rows']}\times{rec['cols']}}}$")


def dims_label(r32, r64):
    """'8192x256' with both byte sizes as a subscript (fp32 / fp64)."""
    sub = mathtext_escape(f"{human_bytes(r32['bytes'])} / {human_bytes(r64['bytes'])}")
    return rf"${r32['rows']}\times{r32['cols']}$" + rf"$_{{\mathrm{{{sub}}}}}$"


def paired(records):
    """fp32 and fp64 records matched on (rows, cols)."""
    r32 = {(r["rows"], r["cols"]): r for r in by_precision(records, "fp32")}
    r64 = {(r["rows"], r["cols"]): r for r in by_precision(records, "fp64")}
    keys = sorted(set(r32) & set(r64))
    return [r32[k] for k in keys], [r64[k] for k in keys]


# --------------------------------------------------------------------------
# drawing helpers
# --------------------------------------------------------------------------
def hbars(ax, labels, series, log_x):
    """Grouped horizontal bars. series = [(name, values, color), ...]."""
    n = len(series)
    y = np.arange(len(labels))
    height = 0.8 / n
    for i, (name, values, color) in enumerate(series):
        # first series on top of each group, matching the legend order
        offset = ((n - 1) / 2 - i) * height
        ax.barh(y + offset, values, height=height, color=color, label=name,
                edgecolor=SURFACE, linewidth=1.0, zorder=3)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_ylim(-0.6, len(labels) - 0.4)
    if log_x:
        ax.set_xscale("log")
    ax.grid(axis="x", which="major", zorder=0)
    ax.tick_params(axis="y", length=0)


def footer(fig, meta, extra=""):
    parts = [f"Run date: {meta.get('run_date', '?')}",
             f"GPU: {meta.get('gpu_device', '?')}",
             f"host memory: {meta.get('host_memory', '?')}"]
    n_runs = meta.get("n_runs")
    if n_runs:
        stat = meta.get("stat", "mean")
        parts.append(f"{stat} of {n_runs} run{'s' if n_runs != 1 else ''}")
    if extra:
        parts.append(extra)
    parts.append(f"script: {SCRIPT_DATE}")
    # Placed just below the figure; bbox_inches="tight" pulls it into the PNG.
    fig.text(0.99, -0.01, "  ·  ".join(parts), ha="right", va="top",
             fontsize=7.5, color=TEXT_2)


def save(fig, out_dir, name):
    path = out_dir / name
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path.relative_to(REPO_ROOT) if path.is_relative_to(REPO_ROOT) else path}")


def fig_height(n_groups, bars_per_group):
    return max(4.0, 0.22 * n_groups * bars_per_group + 1.6)


# --------------------------------------------------------------------------
# transfer time
# --------------------------------------------------------------------------
def plot_transfer_time(records, precision, meta, out_dir):
    recs = by_precision(records, precision)
    if not recs:
        return
    labels = [size_label(r) for r in recs]
    fig, ax = plt.subplots(figsize=(9, fig_height(len(recs), 2)))
    hbars(ax, labels, [
        ("Host → Device (cudaMemcpy H2D)", [r["h2d_ms_median"] for r in recs], BLUE),
        ("Device → Host (cudaMemcpy D2H)", [r["d2h_ms_median"] for r in recs], ORANGE),
    ], log_x=True)
    ax.set_xlabel("Transfer time (ms, median, log scale)")
    ax.set_ylabel("Matrix size (rows × cols)")
    ax.set_title(f"CPU ↔ GPU transfer time, {precision}")
    ax.legend(loc="lower right")
    footer(fig, meta)
    save(fig, out_dir, f"transfer_time_{precision}.png")


def plot_transfer_time_compare(records, meta, out_dir):
    r32, r64 = paired(records)
    if not r32:
        return
    labels = [dims_label(a, b) for a, b in zip(r32, r64)]
    fig, axes = plt.subplots(1, 2, figsize=(13, fig_height(len(r32), 2)),
                             sharey=True)
    for ax, key, title in ((axes[0], "h2d_ms_median", "Host → Device"),
                           (axes[1], "d2h_ms_median", "Device → Host")):
        hbars(ax, labels, [
            ("fp32", [r[key] for r in r32], BLUE),
            ("fp64", [r[key] for r in r64], ORANGE),
        ], log_x=True)
        ax.set_title(title, fontsize=11.5)
        ax.set_xlabel("Transfer time (ms, median, log scale)")
    axes[0].set_ylabel("Matrix (rows × cols), subscript = fp32 / fp64 size")
    axes[1].legend(loc="lower right")
    fig.suptitle("CPU ↔ GPU transfer time, fp32 vs fp64", fontsize=13,
                 fontweight="semibold", color=TEXT)
    footer(fig, meta)
    save(fig, out_dir, "transfer_time_fp32_vs_fp64.png")


# --------------------------------------------------------------------------
# throughput
# --------------------------------------------------------------------------
def draw_theoretical(ax, theo, theo_text):
    ax.axvline(theo, color=REF_LINE, linestyle="--", linewidth=1.5, zorder=4)
    # Label sits left of the line, at the bottom where the small-matrix
    # bars are short, so it stays inside the axes.
    ax.text(theo, 0.02, f"theoretical {theo:.1f} GB/s \n{theo_text} ",
            transform=ax.get_xaxis_transform(), ha="right", va="bottom",
            multialignment="right",
            fontsize=8.5, color=TEXT_2)


def throughput_xlim(ax, values, theo):
    ax.set_xlim(0, max(max(values), theo) * 1.25)


def plot_throughput(records, precision, theo, theo_text, meta, out_dir):
    recs = by_precision(records, precision)
    if not recs:
        return
    labels = [size_label(r) for r in recs]
    h2d = [r["h2d_gbps"] for r in recs]
    d2h = [r["d2h_gbps"] for r in recs]
    fig, ax = plt.subplots(figsize=(9, fig_height(len(recs), 2)))
    hbars(ax, labels, [
        ("Host → Device", h2d, BLUE),
        ("Device → Host", d2h, ORANGE),
    ], log_x=False)
    draw_theoretical(ax, theo, theo_text)
    throughput_xlim(ax, h2d + d2h, theo)
    ax.set_xlabel("Throughput (GB/s, 1 GB = 10⁹ B)")
    ax.set_ylabel("Matrix size (rows × cols)")
    ax.set_title(f"CPU ↔ GPU transfer throughput, {precision}")
    ax.legend(loc="lower right")
    footer(fig, meta)
    save(fig, out_dir, f"throughput_{precision}.png")


def plot_throughput_compare(records, theo, theo_text, meta, out_dir):
    r32, r64 = paired(records)
    if not r32:
        return
    labels = [dims_label(a, b) for a, b in zip(r32, r64)]
    all_values = [r[k] for r in r32 + r64 for k in ("h2d_gbps", "d2h_gbps")]
    fig, axes = plt.subplots(1, 2, figsize=(13, fig_height(len(r32), 2)),
                             sharey=True, sharex=True)
    for ax, key, title in ((axes[0], "h2d_gbps", "Host → Device"),
                           (axes[1], "d2h_gbps", "Device → Host")):
        hbars(ax, labels, [
            ("fp32", [r[key] for r in r32], BLUE),
            ("fp64", [r[key] for r in r64], ORANGE),
        ], log_x=False)
        draw_theoretical(ax, theo, theo_text)
        throughput_xlim(ax, all_values, theo)
        ax.set_title(title, fontsize=11.5, pad=22)
        ax.set_xlabel("Throughput (GB/s, 1 GB = 10⁹ B)")
    axes[0].set_ylabel("Matrix (rows × cols), subscript = fp32 / fp64 size")
    axes[1].legend(loc="lower right")
    fig.suptitle("CPU ↔ GPU transfer throughput, fp32 vs fp64", fontsize=13,
                 fontweight="semibold", color=TEXT)
    footer(fig, meta)
    save(fig, out_dir, "throughput_fp32_vs_fp64.png")


# --------------------------------------------------------------------------
# softmax time
# --------------------------------------------------------------------------
def plot_softmax_time(records, precision, meta, out_dir):
    recs = by_precision(records, precision)
    if not recs:
        return
    labels = [size_label(r) for r in recs]
    threads = recs[0]["cpu_threads"]
    fig, ax = plt.subplots(figsize=(9, fig_height(len(recs), 3)))
    hbars(ax, labels, [
        (f"PyTorch softmax, CPU ({threads} threads)",
         [r["cpu_softmax_ms_median"] for r in recs], BLUE),
        ("register_softmax kernel only",
         [r["kernel_ms_median"] for r in recs], ORANGE),
        ("GPU end-to-end (H2D + kernel + D2H)",
         [r["gpu_e2e_ms_median"] for r in recs], AQUA),
    ], log_x=True)
    ax.set_xlabel("Time to finish softmax (ms, median, log scale)")
    ax.set_ylabel("Matrix size (rows × cols)")
    ax.set_title(f"Softmax time: PyTorch CPU vs CUDA kernel, {precision}")
    ax.legend(loc="lower right")
    footer(fig, meta, extra=f"CPU: {meta.get('cpu', '?')}")
    save(fig, out_dir, f"softmax_time_{precision}.png")


# --------------------------------------------------------------------------
# line plots (x = data size, y = time / throughput / speedup)
# --------------------------------------------------------------------------
def line(ax, x, y, name, color, marker="o", linestyle="-"):
    ax.plot(x, positive_or_nan(y), color=color, linewidth=2, marker=marker,
            markersize=6, linestyle=linestyle, label=name, zorder=3)


def bytes_xaxis(ax, recs, with_dims=True):
    """Log2 x axis at each file size; tick = size, subscript = rows x cols."""
    x = [r["bytes"] for r in recs]
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels([size_label(r) if with_dims else human_bytes(r["bytes"])
                        for r in recs], rotation=45, ha="right")
    ax.minorticks_off()
    ax.set_xlabel("Data size" + (" (rows × cols as subscript)" if with_dims else ""))
    return x


def union_bytes_xaxis(ax, recs):
    sizes = sorted({r["bytes"] for r in recs})
    ax.set_xscale("log", base=2)
    ax.set_xticks(sizes)
    ax.set_xticklabels([human_bytes(b) for b in sizes], rotation=45, ha="right")
    ax.minorticks_off()
    ax.set_xlabel("Data size (bytes moved)")


def plot_transfer_time_line(records, precision, meta, out_dir):
    recs = by_precision(records, precision)
    if not recs:
        return
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = bytes_xaxis(ax, recs)
    line(ax, x, [r["h2d_ms_median"] for r in recs], "Host → Device", BLUE, "o")
    line(ax, x, [r["d2h_ms_median"] for r in recs], "Device → Host", ORANGE, "s")
    ax.set_yscale("log")
    ax.grid(axis="both", which="major", zorder=0)
    ax.set_ylabel("Transfer time (ms, median, log scale)")
    ax.set_title(f"CPU ↔ GPU transfer time vs size, {precision}")
    ax.legend(loc="upper left")
    footer(fig, meta)
    save(fig, out_dir, f"transfer_time_{precision}_line.png")


def plot_transfer_time_line_compare(records, meta, out_dir):
    """x = bytes, so fp32 and fp64 overlap where time depends only on bytes."""
    r32, r64 = by_precision(records, "fp32"), by_precision(records, "fp64")
    if not r32 or not r64:
        return
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, key, title in ((axes[0], "h2d_ms_median", "Host → Device"),
                           (axes[1], "d2h_ms_median", "Device → Host")):
        union_bytes_xaxis(ax, r32 + r64)
        line(ax, [r["bytes"] for r in r32], [r[key] for r in r32], "fp32", BLUE, "o")
        line(ax, [r["bytes"] for r in r64], [r[key] for r in r64], "fp64", ORANGE, "s")
        ax.set_yscale("log")
        ax.grid(axis="both", which="major", zorder=0)
        ax.set_title(title, fontsize=11.5)
    axes[0].set_ylabel("Transfer time (ms, median, log scale)")
    axes[0].legend(loc="upper left")
    fig.suptitle("CPU ↔ GPU transfer time vs bytes moved, fp32 vs fp64",
                 fontsize=13, fontweight="semibold", color=TEXT)
    footer(fig, meta)
    save(fig, out_dir, "transfer_time_fp32_vs_fp64_line.png")


def draw_theoretical_h(ax, theo, theo_text):
    ax.axhline(theo, color=REF_LINE, linestyle="--", linewidth=1.5, zorder=2)
    ax.text(0.01, theo, f" theoretical {theo:.1f} GB/s {theo_text}",
            transform=ax.get_yaxis_transform(), ha="left", va="bottom",
            fontsize=8.5, color=TEXT_2)


def plot_throughput_line(records, precision, theo, theo_text, meta, out_dir):
    recs = by_precision(records, precision)
    if not recs:
        return
    h2d = [r["h2d_gbps"] for r in recs]
    d2h = [r["d2h_gbps"] for r in recs]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = bytes_xaxis(ax, recs)
    line(ax, x, h2d, "Host → Device", BLUE, "o")
    line(ax, x, d2h, "Device → Host", ORANGE, "s")
    draw_theoretical_h(ax, theo, theo_text)
    ax.set_ylim(0, max(max(h2d + d2h), theo) * 1.15)
    ax.grid(axis="both", which="major", zorder=0)
    ax.set_ylabel("Throughput (GB/s, 1 GB = 10⁹ B)")
    ax.set_title(f"CPU ↔ GPU transfer throughput vs size, {precision}")
    ax.legend(loc="center left")
    footer(fig, meta)
    save(fig, out_dir, f"throughput_{precision}_line.png")


def plot_throughput_line_compare(records, theo, theo_text, meta, out_dir):
    r32, r64 = by_precision(records, "fp32"), by_precision(records, "fp64")
    if not r32 or not r64:
        return
    top = max([r[k] for r in r32 + r64 for k in ("h2d_gbps", "d2h_gbps")] + [theo])
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, key, title in ((axes[0], "h2d_gbps", "Host → Device"),
                           (axes[1], "d2h_gbps", "Device → Host")):
        union_bytes_xaxis(ax, r32 + r64)
        line(ax, [r["bytes"] for r in r32], [r[key] for r in r32], "fp32", BLUE, "o")
        line(ax, [r["bytes"] for r in r64], [r[key] for r in r64], "fp64", ORANGE, "s")
        draw_theoretical_h(ax, theo, theo_text)
        ax.set_ylim(0, top * 1.15)
        ax.grid(axis="both", which="major", zorder=0)
        ax.set_title(title, fontsize=11.5)
    axes[0].set_ylabel("Throughput (GB/s, 1 GB = 10⁹ B)")
    axes[0].legend(loc="center left")
    fig.suptitle("CPU ↔ GPU transfer throughput vs bytes moved, fp32 vs fp64",
                 fontsize=13, fontweight="semibold", color=TEXT)
    footer(fig, meta)
    save(fig, out_dir, "throughput_fp32_vs_fp64_line.png")


def plot_softmax_time_line(records, precision, meta, out_dir):
    recs = by_precision(records, precision)
    if not recs:
        return
    threads = recs[0]["cpu_threads"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = bytes_xaxis(ax, recs)
    line(ax, x, [r["cpu_softmax_ms_median"] for r in recs],
         f"PyTorch softmax, CPU ({threads} threads)", BLUE, "o")
    line(ax, x, [r["kernel_ms_median"] for r in recs],
         "register_softmax kernel only", ORANGE, "s")
    line(ax, x, [r["gpu_e2e_ms_median"] for r in recs],
         "GPU end-to-end (H2D + kernel + D2H)", AQUA, "^")
    ax.set_yscale("log")
    ax.grid(axis="both", which="major", zorder=0)
    ax.set_ylabel("Time to finish softmax (ms, median, log scale)")
    ax.set_title(f"Softmax time vs size: PyTorch CPU vs CUDA kernel, {precision}")
    ax.legend(loc="upper left")
    footer(fig, meta, extra=f"CPU: {meta.get('cpu', '?')}")
    save(fig, out_dir, f"softmax_time_{precision}_line.png")


def plot_softmax_time_line_compare(records, meta, out_dir):
    """fp32 and fp64 side by side on the same matrix sizes and time scale."""
    r32, r64 = paired(records)
    if not r32:
        return
    threads = r32[0]["cpu_threads"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True)
    for ax, recs, precision in ((axes[0], r32, "fp32"), (axes[1], r64, "fp64")):
        x = accuracy_xaxis(ax, recs)
        line(ax, x, [r["cpu_softmax_ms_median"] for r in recs],
             f"PyTorch softmax, CPU ({threads} threads)", BLUE, "o")
        line(ax, x, [r["kernel_ms_median"] for r in recs],
             "register_softmax kernel only", ORANGE, "s")
        line(ax, x, [r["gpu_e2e_ms_median"] for r in recs],
             "GPU end-to-end (H2D + kernel + D2H)", AQUA, "^")
        ax.set_yscale("log")
        ax.grid(axis="both", which="major", zorder=0)
        ax.set_title(precision, fontsize=11.5)
    axes[0].set_ylabel("Time to finish softmax (ms, log scale)")
    axes[0].legend(loc="upper left")
    fig.suptitle("Softmax time vs size: PyTorch CPU vs CUDA kernel, fp32 vs fp64",
                 fontsize=13, fontweight="semibold", color=TEXT)
    footer(fig, meta, extra=f"CPU: {meta.get('cpu', '?')}")
    save(fig, out_dir, "softmax_time_fp32_vs_fp64_line.png")


def plot_speedup_line(records, meta, out_dir):
    """GPU speedup over PyTorch CPU = CPU time / GPU time. Above 1 the GPU
    wins, below 1 the CPU wins."""
    r32, r64 = paired(records)
    if not r32:
        return
    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = accuracy_xaxis(ax, r32)
    for recs, precision, style in ((r32, "fp32", "-"), (r64, "fp64", "--")):
        cpu = np.array([r["cpu_softmax_ms_median"] for r in recs])
        line(ax, x, cpu / np.array([r["kernel_ms_median"] for r in recs]),
             f"kernel only, {precision}", ORANGE, "s", style)
        line(ax, x, cpu / np.array([r["gpu_e2e_ms_median"] for r in recs]),
             f"end-to-end (H2D + kernel + D2H), {precision}", AQUA, "^", style)
    ax.axhline(1.0, color=REF_LINE, linestyle=":", linewidth=1.5, zorder=2)
    ax.text(0.01, 1.0, " GPU faster ↑", transform=ax.get_yaxis_transform(),
            ha="left", va="bottom", fontsize=8.5, color=TEXT_2)
    ax.text(0.01, 1.0, " CPU faster ↓", transform=ax.get_yaxis_transform(),
            ha="left", va="top", fontsize=8.5, color=TEXT_2)
    ax.set_yscale("log")
    ax.grid(axis="both", which="major", zorder=0)
    ax.set_ylabel("GPU speedup over PyTorch CPU (CPU time / GPU time, log)")
    threads = r32[0]["cpu_threads"]
    ax.set_title(f"Where the GPU beats the CPU (PyTorch, {threads} threads)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    footer(fig, meta, extra=f"CPU: {meta.get('cpu', '?')}")
    save(fig, out_dir, "softmax_speedup_line.png")


# --------------------------------------------------------------------------
# accuracy
# --------------------------------------------------------------------------
def positive_or_nan(values):
    """Log axes cannot show 0 (exact match); those points are dropped."""
    arr = np.asarray(values, dtype=float)
    return np.where(arr > 0, arr, np.nan)


def accuracy_xaxis(ax, recs):
    x = [r["rows"] for r in recs]
    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.set_xticklabels([rf"${r['rows']}\times{r['cols']}$" for r in recs],
                       rotation=45, ha="right")
    ax.minorticks_off()
    ax.set_xlabel("Matrix size (rows × cols)")
    return x


def draw_eps(ax, precision):
    eps = MACHINE_EPS[precision]
    ax.axhline(eps, color=REF_LINE, linestyle=":", linewidth=1.2, zorder=2)
    ax.text(1.0, eps, f" {precision} machine ε = {eps:.2e}",
            transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=8, color=TEXT_2)


EXPF_NOTE = ("Note: the kernel calls expf() (single precision) instead of exp(),\n"
             "even for fp64, so fp64 error stays near fp32 level instead of\n"
             "approaching fp64 machine ε.")


def draw_expf_note(ax):
    ax.text(0.01, 0.10, EXPF_NOTE, transform=ax.transAxes, ha="left",
            va="bottom", fontsize=8.5, color=TEXT_2, zorder=5,
            bbox=dict(boxstyle="round,pad=0.4", facecolor=SURFACE,
                      edgecolor=GRID))


def plot_accuracy(records, precision, meta, out_dir):
    recs = by_precision(records, precision)
    if not recs:
        return
    fig, ax = plt.subplots(figsize=(9, 5))
    x = accuracy_xaxis(ax, recs)
    for name, key, color, marker in (
            ("Max absolute error", "max_abs_err", BLUE, "o"),
            ("Mean absolute error", "mean_abs_err", ORANGE, "s"),
            ("Max row-sum deviation |Σ−1|", "max_row_sum_dev", AQUA, "^")):
        ax.plot(x, positive_or_nan([r[key] for r in recs]), color=color,
                linewidth=2, marker=marker, markersize=6, label=name, zorder=3)
    draw_eps(ax, precision)
    if precision == "fp64":
        draw_expf_note(ax)
    ax.set_yscale("log")
    ax.grid(axis="y", which="major", zorder=0)
    ax.set_ylabel("Error vs torch.softmax (log scale)")
    ax.set_title(f"Numerical accuracy: register_softmax vs PyTorch, {precision}")
    ax.legend(loc="best")
    bad = [r for r in recs if r["all_finite"] != "True"]
    extra = f"NON-FINITE output in {len(bad)} case(s)" if bad else ""
    footer(fig, meta, extra=extra)
    save(fig, out_dir, f"accuracy_{precision}.png")


def plot_accuracy_compare(records, meta, out_dir):
    r32, r64 = paired(records)
    if not r32:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    for ax, key, title in ((axes[0], "max_abs_err", "Max absolute error"),
                           (axes[1], "mean_abs_err", "Mean absolute error")):
        x = accuracy_xaxis(ax, r32)
        ax.plot(x, positive_or_nan([r[key] for r in r32]), color=BLUE,
                linewidth=2, marker="o", markersize=6, label="fp32", zorder=3)
        ax.plot(x, positive_or_nan([r[key] for r in r64]), color=ORANGE,
                linewidth=2, marker="s", markersize=6, label="fp64", zorder=3)
        draw_eps(ax, "fp32")
        draw_eps(ax, "fp64")
        draw_expf_note(ax)
        ax.set_yscale("log")
        ax.grid(axis="y", which="major", zorder=0)
        ax.set_title(title, fontsize=11.5)
    axes[0].set_ylabel("Error vs torch.softmax (log scale)")
    axes[1].legend(loc="best")
    fig.suptitle("Numerical accuracy: register_softmax vs PyTorch, fp32 vs fp64",
                 fontsize=13, fontweight="semibold", color=TEXT)
    footer(fig, meta)
    save(fig, out_dir, "accuracy_fp32_vs_fp64.png")


# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Plot CPU vs GPU softmax comparison")
    p.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR,
                   help="where the CSV is read from and the PNGs are saved")
    p.add_argument("--csv-name", default=DEFAULT_CSV_NAME)
    p.add_argument("--channels", type=float, default=1,
                   help="memory channels in the theoretical bandwidth formula")
    p.add_argument("--data-rate", type=float, default=3200,
                   help="effective data rate in MT/s")
    p.add_argument("--bus-width", type=float, default=8,
                   help="bus width in BYTES per channel (64-bit = 8)")
    return p.parse_args()


def main():
    args = parse_args()
    csv_path = args.results_dir / args.csv_name
    if not csv_path.exists():
        raise SystemExit(f"{csv_path} not found. Run run_cpu_gpu_comparison.py first.")

    records = load_csv(csv_path)
    meta_path = args.results_dir / "cpu_gpu_run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if records:
        meta.setdefault("run_date", records[0]["run_date"])
        meta.setdefault("gpu_device", records[0]["gpu_device"])
        meta.setdefault("host_memory", records[0]["host_memory"])

    theo = args.channels * args.data_rate * args.bus_width / 1000
    theo_text = (f"= {args.channels:g} ch × {args.data_rate:g} MT/s × "
                 f"{args.bus_width:g} B / 1000")
    print(f"Theoretical throughput: {theo:.2f} GB/s ({theo_text.lstrip('= ')})")

    out_dir = args.results_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    for precision in ("fp32", "fp64"):
        plot_transfer_time(records, precision, meta, out_dir)
    plot_transfer_time_compare(records, meta, out_dir)

    for precision in ("fp32", "fp64"):
        plot_throughput(records, precision, theo, theo_text, meta, out_dir)
    plot_throughput_compare(records, theo, theo_text, meta, out_dir)

    for precision in ("fp32", "fp64"):
        plot_softmax_time(records, precision, meta, out_dir)

    for precision in ("fp32", "fp64"):
        plot_accuracy(records, precision, meta, out_dir)
    plot_accuracy_compare(records, meta, out_dir)

    # line plots
    for precision in ("fp32", "fp64"):
        plot_transfer_time_line(records, precision, meta, out_dir)
    plot_transfer_time_line_compare(records, meta, out_dir)
    for precision in ("fp32", "fp64"):
        plot_throughput_line(records, precision, theo, theo_text, meta, out_dir)
    plot_throughput_line_compare(records, theo, theo_text, meta, out_dir)
    for precision in ("fp32", "fp64"):
        plot_softmax_time_line(records, precision, meta, out_dir)
    plot_softmax_time_line_compare(records, meta, out_dir)
    plot_speedup_line(records, meta, out_dir)


if __name__ == "__main__":
    main()
