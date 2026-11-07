# GPU-FPGA Softmax Characterization

SiliconDivide is a workspace for characterizing GPU and FPGA softmax implementations.
The repository now follows the GPU-FPGA-Softmax-Characterization layout; the local
checkout folder remains named `SiliconDivide`.

## Current implementation

- CUDA register-tiled softmax with warp and block maximum/sum reductions.
- A CUDA benchmark using 256 rows, 7000 columns, float32 values, and 512 threads per block.
- The original NumPy/PyTorch correctness validator.

Other requested source files are explicitly marked TODO scaffolds. FPGA, Triton,
naive/vectorized CUDA, input-generation, profiling, and comparison implementations
are not yet available. No performance or correctness results are claimed.

## Repository layout

```text
GPU-FPGA-Softmax-Characterization/   # this checkout: SiliconDivide/
|-- README.md
|-- LICENSE
|-- .gitignore
|-- .vscode/                       # preserved editor settings
|   `-- settings.json
|-- src/
|   |-- gpu/
|   |   |-- cuda/
|   |   |   |-- softmax/
|   |   |   |   |-- register_tiled.cu
|   |   |   |   |-- naive.cu
|   |   |   |   `-- vectorized.cu
|   |   |   `-- reductions/
|   |   |       |-- max_reduction.cuh
|   |   |       `-- sum_reduction.cuh
|   |   `-- triton/
|   |       `-- softmax.py
|   |-- fpga/
|   |   |-- hls/
|   |   |   |-- softmax/
|   |   |   |   |-- softmax.cpp
|   |   |   |   `-- softmax.h
|   |   |   `-- reductions/
|   |   |       |-- max_reduction.cpp
|   |   |       `-- sum_reduction.cpp
|   |   |-- testbench/
|   |   |   `-- softmax_tb.cpp
|   |   `-- host/
|   |       `-- host.cpp
|   `-- reference/
|       `-- pytorch_softmax.py
|-- benchmarks/
|   |-- gpu/
|   |   |-- cuda_benchmark.cu
|   |   `-- profile.sh
|   |-- fpga/
|   |   |-- latency_measurement/
|   |   `-- synthesis_reports/
|   `-- comparative/
|       `-- compare.py
|-- validation/
|   |-- validate.py
|   |-- generate_inputs.py
|   `-- test_configurations.json
|-- experiments/
|   |-- workload_sizes/
|   |-- precision/
|   `-- data_placement/
|-- results/
|   |-- gpu/
|   |   |-- timing/
|   |   `-- ncu/
|   |-- fpga/
|   |   |-- timing/
|   |   |-- resource_utilization/
|   |   `-- synthesis/
|   |-- correctness/
|   `-- comparisons/
|-- logs/
|   |-- implementation_log.md
|   |-- optimization_log.md
|   |-- experiment_log.md
|   `-- known_issues.md
|-- docs/
|   |-- research_proposal.md
|   |-- methodology.md
|   |-- gpu_architecture.md
|   |-- fpga_architecture.md
|   |-- numerical_accuracy.md
|   `-- hardware_environment.md
|-- scripts/
|   |-- setup_gpu.sh
|   `-- run_validation.sh
`-- build/                         # ignored local build artifacts
    `-- gpu/
        `-- softmax                # preserved original Linux ELF executable
```

Empty directories contain `.gitkeep` files so Git retains the layout.

## Build and validate

Prerequisites: an NVIDIA GPU, a compatible CUDA toolkit with `nvcc`, and Python
with NumPy and PyTorch installed. Shell scripts require Bash.

Run the following from the repository root in Linux, WSL, or another configured
Bash/CUDA environment:

```bash
mkdir -p build/gpu
nvcc -O3 benchmarks/gpu/cuda_benchmark.cu -o build/gpu/softmax
./build/gpu/softmax
python validation/validate.py
# Alternatively, after running the benchmark:
bash scripts/run_validation.sh
```

The benchmark includes the kernel source, which includes the reduction headers;
compile the benchmark translation unit as shown above.

The benchmark writes `input.bin` and `cuda_output.bin` in the working directory.
The validator reads them from that same directory and prints PASS or FAIL.
Its original behavior is preserved, including its process exit behavior.
`validation/test_configurations.json` documents the current constants; the
existing benchmark and validator do not load this file.

For native Windows CUDA builds, use an `.exe` output name and run it from the
repository root. The preserved executable is a Linux binary and must be rebuilt
for a different target environment.

## Original file mapping

| Original path | New location |
| --- | --- |
| `src/softmax_register_cached.cu` kernel | `src/gpu/cuda/softmax/register_tiled.cu` |
| Same file, maximum reductions | `src/gpu/cuda/reductions/max_reduction.cuh` |
| Same file, sum reductions | `src/gpu/cuda/reductions/sum_reduction.cuh` |
| Same file, `main()` and timing | `benchmarks/gpu/cuda_benchmark.cu` |
| `src/validate.py` | `validation/validate.py` |
| `src/softmax` | `build/gpu/softmax` |
| `.vscode/settings.json` | Preserved in place |

See `logs/known_issues.md` for current implementation limits and `docs/` for
methodology and architecture notes. `LICENSE` is a placeholder pending the
project owner's license selection.
