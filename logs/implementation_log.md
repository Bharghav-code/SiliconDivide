# Implementation log

## Repository organization

- Split the existing CUDA source into reduction headers, a register-tiled kernel, and a benchmark entry point. Original function bodies are preserved.
- Moved the existing validator to `validation/validate.py` without changing its contents.
- Preserved the original Linux ELF executable at `build/gpu/softmax` and existing `.vscode/settings.json`.
- Added the requested directory scaffold. Missing implementations are marked TODO.
