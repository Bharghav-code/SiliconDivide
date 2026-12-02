# CPU vs GPU softmax comparison

Date: 2026-12-02

**Question.** At what data size does the GPU beat the CPU for softmax, and how
does CPU ↔ GPU transfer time grow with size?

| | |
| --- | --- |
| GPU | NVIDIA GeForce RTX 3050 A Laptop GPU, WSL2 |
| CPU | Intel Core 5 210H, PyTorch 2.9.1 softmax with 12 threads (all logical cores) |
| Kernel | `register_softmax` (`src/gpu/cuda/softmax/register_tiled.cu`), 512 threads per block |
| Inputs | `validation/test_CPU_GPU/`: 1 to 8192 rows × 256 columns, fp32 and fp64, 1 KiB to 16 MiB |
| Host memory | pageable (ordinary `std::vector`), device buffers from `cudaMalloc` |
| Runs | 21. Each run times every step 50 times after 10 warmup runs and keeps the median. The numbers here are the **median of the 21 run medians**. |
| Scripts | `validation/cpu_gpu_comparision/` |
| All values | [`cpu_gpu_plots/cpu_gpu_summary.md`](cpu_gpu_plots/cpu_gpu_summary.md) (table), [`cpu_gpu_plots/cpu_gpu_results.csv`](cpu_gpu_plots/cpu_gpu_results.csv), single runs in [`cpu_gpu_plots/runs/`](cpu_gpu_plots/runs/) |

The shape models attention. The scores have shape [batch, heads, seq_q,
seq_k] and softmax runs along seq_k. So there are many rows (batch × heads ×
seq_q), and the row length is the key sequence length, here 256.

"GPU end-to-end" means copy to the GPU + kernel + copy back. That's what an
application pays when the data starts and ends on the CPU. "Kernel only" assumes
the data is already on the GPU.

## Key results

1. **With the copies included, the CPU is faster at every size tested, but the
   gap closes as the size grows.** The GPU end-to-end path is 57× slower than
   the CPU for one row. At the largest size it is 1.46× slower in fp32
   (3.86 vs 2.64 ms at 8 MiB) and 1.52× slower in fp64 (8.22 vs 5.42 ms at
   16 MiB). The two don't meet within 16 MiB.
2. **With the data already on the GPU, the kernel beats the CPU from about 512
   rows (512 KiB) in fp32 and about 1024 rows in fp64.** It reaches 5.4× faster
   in fp32 (0.49 vs 2.64 ms) and 3.8× in fp64 (1.41 vs 5.42 ms). At small sizes
   the CPU wins, because the kernel time never drops below about 0.03 to
   0.045 ms (launch and timing overhead under WSL2).
3. **Copies are most of the GPU's end-to-end time.** At 8 MiB fp32, the two
   copies take 3.03 ms of the 3.86 ms. The kernel is 13%.
4. **Copy time has two regimes, with the break at about 128 to 256 KiB.**
   - Below the break, every copy costs about the same, roughly 0.05 to 0.07 ms.
     That's a fixed per-copy cost.
   - Above it, the time grows in proportion to size: doubling the data about
     doubles the time (1 → 2 → 4 → 8 MiB H2D: 0.20 → 0.31 → 0.60 → 1.37 ms).
   - On the log-log graph that is a straight, steep line. The growth is linear
     in bytes, not exponential. Roughly: time ≈ fixed cost + bytes / 5 to
     6 GB/s.
5. **Copy time depends only on bytes, not on fp32 vs fp64.** Against bytes
   moved, the two curves lie on top of each other.
6. **Throughput stays well below the 25.6 GB/s line.** The best was 7.0 GB/s
   host → device (at 4 MiB) and 5.1 GB/s device → host (at 8 to 16 MiB). That is 3.7×
   and 5× below the line. See [Why throughput is far below 25.6 GB/s](#why-throughput-is-far-below-256-gbs).
7. **Accuracy stays flat as the matrix grows.**
   - fp32: max relative error 3.0e-7 to 8.4e-7 (up to about 7 × fp32 machine ε),
     mean absolute error flat at about 3.3e-10.
   - The max error creeps up only because more elements are sampled. Each row
     is independent and row length stays 256, so no error builds up.
   - fp64 is limited by `expf` (see [Known issues](#known-issues-for-this-comparison)).

| Rows × 256 | Size fp32 | H2D (ms) | D2H (ms) | Kernel (ms) | GPU end-to-end (ms) | PyTorch CPU (ms) | Kernel speedup | End-to-end speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 KiB | 0.073 | 0.048 | 0.040 | 0.132 | 0.0023 | 0.06 | 0.02 |
| 64 | 64 KiB | 0.062 | 0.056 | 0.043 | 0.159 | 0.0143 | 0.33 | 0.09 |
| 256 | 256 KiB | 0.081 | 0.096 | 0.047 | 0.239 | 0.0386 | 0.82 | 0.16 |
| 512 | 512 KiB | 0.116 | 0.154 | 0.044 | 0.379 | 0.0594 | 1.35 | 0.16 |
| 1024 | 1 MiB | 0.196 | 0.271 | 0.079 | 0.622 | 0.368 | 4.66 | 0.59 |
| 4096 | 4 MiB | 0.599 | 0.845 | 0.295 | 1.949 | 1.250 | 4.24 | 0.64 |
| 8192 | 8 MiB | 1.369 | 1.662 | 0.489 | 3.862 | 2.641 | 5.40 | 0.68 |

fp32, median of 21 runs. Speedup = CPU time / GPU time; above 1 the GPU is
faster. fp64 and every size are in [`cpu_gpu_summary.md`](cpu_gpu_plots/cpu_gpu_summary.md).

## Graphs

### Softmax time: PyTorch CPU vs CUDA kernel

![Softmax time vs size, fp32 vs fp64](cpu_gpu_plots/softmax_time_fp32_vs_fp64_line.png)

The same data as a speedup: CPU time / GPU time. Above the dotted line the
GPU wins.

![GPU speedup over PyTorch CPU](cpu_gpu_plots/softmax_speedup_line.png)

### Transfer time

![Transfer time vs bytes moved, fp32 vs fp64](cpu_gpu_plots/transfer_time_fp32_vs_fp64_line.png)

### Transfer throughput

![Transfer throughput vs bytes moved, fp32 vs fp64](cpu_gpu_plots/throughput_fp32_vs_fp64_line.png)

### Numerical accuracy: kernel vs PyTorch

![Accuracy, fp32 vs fp64](cpu_gpu_plots/accuracy_fp32_vs_fp64.png)

## Why throughput is far below 25.6 GB/s

Still open. These are the likely causes, with a way to check each one.

1. **25.6 GB/s is the host memory (RAM) bandwidth, not the bandwidth of the
   path to the GPU.** It comes from channels × data rate × bus width =
   1 × 3200 MT/s × 8 B. A copy to the GPU also crosses the PCIe link, and the
   copy can't be faster than its slowest part. Theoretical PCIe bandwidth per
   direction:

   | Link | Bandwidth |
   | --- | --- |
   | Gen3 x8 | ≈ 7.9 GB/s |
   | Gen4 x4 | ≈ 7.9 GB/s |
   | Gen4 x8 | ≈ 15.8 GB/s |
   | Gen4 x16 | ≈ 31.5 GB/s |

   Laptop GPUs often use x8 or fewer lanes, and drop to a lower PCIe
   generation when idle. If this link behaves like ≈ 7.9 GB/s, the measured
   7.0 GB/s is already close to its limit. Check while the benchmark is
   running:

   ```bash
   nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
   ```

2. **Pageable memory adds a copy on the CPU side.** The GPU can only read
   pinned (page-locked) memory directly. For an ordinary buffer the driver
   first copies the data into a pinned staging buffer on the CPU, then sends
   it. So each byte crosses RAM more than once, and the two steps don't fully
   overlap. To check, re-run with `--pinned`:
   - If throughput rises a lot, pageable memory is the bottleneck.
   - If it stays near 7 GB/s, the link is.

   ```bash
   python validation/cpu_gpu_comparision/run_cpu_gpu_comparison.py --pinned
   ```

3. **WSL2 adds overhead.** Under WSL2 the GPU goes through a paravirtualized
   driver. That adds a cost to every call and may slow pageable copies further.
   The fixed per-copy cost seen here (≈ 0.05 to 0.07 ms) is several times what
   native Linux usually shows. To check, compare with the same test on native
   Windows or Linux, or with NVIDIA's `nvbandwidth` tool under WSL2.

4. **The fixed per-copy cost only matters for small copies.** It keeps
   throughput near zero below 64 KiB, but at 8 MiB it's under 5% of the copy
   time. So it doesn't explain the gap at large sizes.

Also unexplained: host → device throughput peaks at 4 MiB (7.0 GB/s), then
falls to 5.1 GB/s at 16 MiB, while device → host keeps rising slowly. A guess
is that the CPU-side staging copy runs faster while the data still fits in the
CPU cache. The pinned run would also test this.

## Known issues for this comparison

These were moved here from `logs/known_issues.md`.

- **The fp64 kernel computes exponentials in single precision.**
  `register_softmax` calls `expf()` for every `T`. With `T = double`, x − max is
  converted to float before the exponential. With |x − max| up to about 25 for
  these inputs, that alone gives a relative error up to about
  25 × 2⁻²⁴ ≈ 1.5e-6.
  - Measured fp64 max relative error: up to 2.0e-6, larger than fp32's 8.4e-7.
    The fp64 error stays near fp32 level instead of approaching fp64 machine ε
    (2.2e-16).
  - fp64 row sums still stay within 6.7e-16 of 1, because the kernel
    normalizes in double. So a row-sum check can't detect this.
  - Kept on purpose for now: fp64 is only a comparison point for fp32, and
    the main low-precision comparison will be fp16. The fp64 accuracy graphs
    carry a note saying so.
- **PyTorch CPU timings are noisy.** Within one run the spread is often larger
  than the median.
  - Across the 21 runs, a few had CPU stalls of up to about 17 ms at sizes
    where a typical run takes about 0.01 ms.
  - Those runs pull the mean far from a typical run. At 8 MiB fp32 the mean
    CPU time is 3.45 ms, but the median is 2.64 ms. With the mean, the GPU
    end-to-end path looked almost level with the CPU at 8 MiB (0.90×). With the
    median it is 0.68×.
  - That is why runs are combined by median. The mean is still in the CSV
    (`*_mean` columns) and in the summary's "CPU mean" column, and
    `aggregate_cpu_gpu_runs.py --stat mean` switches back.
  - The largest outliers all come from one run, `2026-12-02_075452`. In that
    run every size took about 16 to 17 ms per call, from 2 rows (typical
    0.008 ms) to fp64 8192 rows (typical 5.4 ms). The cost didn't depend on
    the work, so for those few seconds the process was waiting, not
    computing.
  - 16 to 17 ms is just over one Windows scheduler timer tick (15.6 ms). A
    likely cause is that the Windows host took CPU time away from the WSL2
    virtual machine. PyTorch's softmax then had to wait for the next tick.
    Not confirmed.
  - The smaller outliers (2 to 30× typical) are spread across all runs. They
    fit the same picture: with all 12 threads busy, PyTorch waits for the
    slowest thread, so any thread that gets descheduled delays the whole call.
  - Next: runs with `--threads 1` and `--threads 4`, on mains power, with
    nothing else running on Windows.
- **The kernel moves data well below the GPU's memory bandwidth on these short
  rows.** 8192 × 256 fp32 moves 16.8 MB (read + write) in 0.489 ms, about
  34 GB/s. fp64 manages about 24 GB/s. The 15 November Nsight Compute profile of
  256 × 7000 reached about 190 GB/s.
  - Hypothesis: each block does only 1 KiB of work, with half its threads idle
    and three barriers, so the kernel is limited by latency and blocks in
    flight, not bandwidth.
  - Not yet profiled. Check achieved occupancy with Nsight Compute on
    8192 × 256.
  - The planned 128-thread vectorized kernel targets this.
- **fp64 takes 2.9× as long as fp32 in the kernel for 2× the bytes**
  (1.41 vs 0.49 ms at 8192 rows). Hypothesis: the fp64 compare, subtract and
  divide run at this GPU's low fp64 rate.
- **Kernel-only times below about 512 rows are mostly overhead.** The
  0.03 to 0.045 ms floor is launch and event-timing overhead under WSL2, not
  kernel work.
- **The benchmark's thread count is fixed at 512.**
  `validation/cpu_gpu_comparision/cpu_gpu_memTransfer.cu` launches with
  `THREADS_PER_BLOCK 512`. It must be changed when the vectorized (128-thread)
  kernel is benchmarked. At 256 columns, half of each block's threads hold no
  data in this run (known and accepted).
- **The 25.6 GB/s line is a host memory figure, not a transfer limit.** See the
  section above.
- **There's an empty placeholder file.** `validation/cpu_gpu_memTransfer.cu`
  sits next to the real file in `validation/cpu_gpu_comparision/`.

## Next steps

- Run with `--pinned`, and record the PCIe generation and width while it runs.
- Run with `--threads 1` and `--threads 4` to steady the CPU side and see where
  multithreading starts to help.
- Profile 8192 × 256 fp32 with Nsight Compute (achieved occupancy, memory
  throughput).
- Vectorized kernel at 128 threads per block, then fp16 storage with fp32
  math.
