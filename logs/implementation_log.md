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
