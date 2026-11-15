# Numerical accuracy

The existing CUDA implementation subtracts the row maximum before exponentiation. The benchmark uses float32 data.

The existing validator uses PyTorch softmax as its reference, absolute tolerance `1e-6`, and relative tolerance `1e-4`. It reports absolute and relative errors, failing element counts, and row-sum deviation. It also checks finite, nonnegative outputs.

Random, very large positive, and very large negative inputs are covered by `validation/validate_cases.py`; all four cases pass (see `logs/experiment_log.md`).

TODO: Add a float64 reference and precision comparisons (half precision, fixed point).
