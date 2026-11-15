# SiliconDivide

**When does moving softmax to a GPU or an FPGA pay off?**

GPUs compute softmax so quickly that, for small inputs, the arithmetic is no
longer the main cost. Launching the kernel and moving the data are. This
project measures where those fixed costs dominate, and whether a streaming
FPGA pipeline gives lower or more predictable latency in that region.

## Status

| Part | State |
| --- | --- |
| CUDA softmax kernel (register-tiled) | Working, verified against PyTorch |
| Verification suite (4 input distributions) | Working, all cases pass |
| Nsight Compute profile | First profile taken |
| Benchmark timing across input sizes | Not started; the current timer is not trusted |
| Naive and vectorized CUDA, Triton | Scaffold only |
| FPGA (HLS) design | Scaffold only |

## Findings so far

One profiled launch on a 256 × 7000 float32 input, RTX 3050 under WSL2, with
the data already on the device:

| Metric | Reading |
| --- | --- |
| Kernel duration | 75.71 µs |
| Memory throughput | 78.33% |
| Compute throughput | 36.92% |

The kernel is **memory-bound**: it moves about 190 GB/s and spends its stalls
waiting on loads, not on arithmetic. The remaining gains are in moving fewer
bytes (half precision is the next step), not in faster maths. This is a single
profiler reading, not a benchmark result. Details are in
[logs/experiment_log.md](logs/experiment_log.md).

## How the kernel works

[src/gpu/cuda/softmax/register_tiled.cu](src/gpu/cuda/softmax/register_tiled.cu)
assigns one block of 512 threads to each row.

1. Each thread loads up to 16 values into registers and finds its local maximum.
2. The row maximum is reduced with warp shuffles, then across warps through
   shared memory.
3. Each thread computes `exp(x - max)` in place and the row sum is reduced the
   same way.
4. Each thread divides its values by the sum and writes them out.

Subtracting the row maximum first keeps very large or very negative inputs from
overflowing or underflowing. A row can hold at most 16 × 512 = 8192 columns.

## Quick start

You need an NVIDIA GPU, the CUDA toolkit (`nvcc`), and Python with NumPy and
PyTorch. Run everything from the repository root in Linux or WSL.

Generate the test inputs:

```bash
python validation/generate_inputs.py
```

Build the test runner:

```bash
mkdir -p build/gpu && nvcc -O2 -o build/gpu/run_cases validation/run_cases.cu
```

Run the kernel on every case and compare with PyTorch:

```bash
python validation/validate_cases.py --runner build/gpu/run_cases
```

Each case prints PASS or FAIL, and the command exits non-zero if any case fails.

### Test cases

All cases are 32 × 7000 float32 by default (`--rows` and `--columns` change this).

| Case | Values | What it tests |
| --- | --- | --- |
| `ramp_1_to_n` | every row is 1, 2, ..., 7000 | a wide, ordered range |
| `random` | normal, mean 0, standard deviation 4 | typical logits |
| `skewed_high` | normal, mean +10000 | overflow in `exp` |
| `skewed_low` | normal, mean -10000 | underflow in `exp` |

### Profiling

Generate a larger input set, then profile one launch with Nsight Compute:

```bash
python validation/generate_inputs.py --rows 256 --out-dir validation/profile_data
```

```bash
ncu --set full -o results/gpu/ncu/softmax_random build/gpu/run_cases validation/profile_data/random_input.bin validation/profile_data/random_cuda_output.bin 256 7000
```

Open the resulting `results/gpu/ncu/softmax_random.ncu-rep` in `ncu-ui`.

## Repository layout

```text
src/
  gpu/cuda/softmax/      register_tiled.cu (working); naive.cu, vectorized.cu (scaffolds)
  gpu/cuda/reductions/   warp and block max / sum reductions
  gpu/triton/            scaffold
  fpga/                  HLS sources, testbench, host (scaffolds)
  reference/             scaffold
validation/              input generator, CUDA test runner, PyTorch checkers
benchmarks/              GPU benchmark and profiling script; FPGA and comparison scaffolds
experiments/             workload size, precision, data placement (empty)
results/                 profiles, timings, correctness output
logs/                    implementation, optimization, experiment logs; known issues
docs/                    methodology, architecture, accuracy, hardware notes
scripts/                 setup and validation helpers
build/                   local build output (not committed)
```

Generated inputs and outputs under `validation/test_data/` and
`validation/profile_data/` are not committed; regenerate them with the
commands above.

## Older single-case check

`benchmarks/gpu/cuda_benchmark.cu` and `validation/validate.py` are the
original 256 × 7000 check on a sequential input. They still work, but the
benchmark's printed kernel time should not be used: it disagrees with the
profiler and is due to be rewritten.

```bash
nvcc -O3 benchmarks/gpu/cuda_benchmark.cu -o build/gpu/softmax && ./build/gpu/softmax && python validation/validate.py
```

## Known limits

See [logs/known_issues.md](logs/known_issues.md). The main ones:

- Rows wider than 8192 columns are not supported by the current kernel.
- The block size must be a multiple of 32.
- Timing numbers from the benchmark program are not yet reliable.

## License

Not yet selected; `LICENSE` is a placeholder.
