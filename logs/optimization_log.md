# Optimization log

Each entry records what changed, why, and what was measured. Timings are only
entered when they come from a trusted measurement.

## 1. Loop structure that keeps row values in registers

**Kernel:** `src/gpu/cuda/softmax/register_tiled.cu`

**Change.** The looping structure was reworked so that each thread's values
are held in registers and not in local memory.

- Each thread owns a fixed-size array of 16 values (`MAX_ELEMENTS_PER_THREADS`).
- The three loops (load and max, exponentiate and sum, normalise and store)
  have a constant trip count of 16 and are marked `#pragma unroll`.
- With a constant trip count and constant indices, the compiler can assign
  every array slot to a register. A loop whose bound depends on a runtime
  value would force the array onto the thread's local-memory stack instead.

**Why it matters.** Softmax touches each value three times. With the values
in registers, the input is read from global memory once and the exponentials
are reused for the normalise step without a second read or a local-memory
round trip.

**Cost.** A thread can hold at most 16 values, so a row is limited to
16 × threads per block columns (8192 at 512 threads). See
`logs/known_issues.md`.

**Correctness.** All four verification cases pass against `torch.softmax`
(see `logs/experiment_log.md`).

**Measured state after the change.** One profiled launch, 256 × 7000 float32
random input, RTX 3050 under WSL2:

| Metric | Reading |
| --- | --- |
| Kernel duration | 75.71 µs |
| Memory throughput | 78.33% |
| Compute throughput | 36.92% |
| L1 sectors per request | 4 |

No timing was recorded for the version before this change, so the size of the
improvement is not stated.

## Candidates not yet tried

- Half-precision input and output, to halve the bytes moved. Plan
  (2 December 2026): store fp16, but compute max, exp and sum in fp32
  (`__half2float` / `__float2half`), as PyTorch does. fp16 has a machine
  epsilon of about 9.8e-4, and summing thousands of values in fp16 drops the
  small ones. Check accuracy against an fp64 reference as well as torch's
  fp16 softmax.
- Short-row baseline to beat (2 December 2026, CPU vs GPU run, 512 threads
  per block): 8192 × 256 fp32 in 0.489 ms (about 34 GB/s effective) and fp64
  in 1.410 ms.
- Vector loads, to issue fewer load instructions for the same data. Plan
  (2 December 2026): a vectorized kernel at 128 threads per block for 256
  columns (`float2` for fp32, `half2` for fp16). Wider loads (`float4`, or
  8 halves in 16 bytes) would bring a 256-column row down to 64 or 32 threads.
  At 32 threads a row fits one warp, so the reduction needs only shuffles,
  with no shared memory or `__syncthreads()`.
- Separate storage and compute types in the kernel template
  (`template<typename T_store, typename T_compute>`), choosing the exp
  function from the compute type. This would also remove the `expf`
  limitation on fp64.
