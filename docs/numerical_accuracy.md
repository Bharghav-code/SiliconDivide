# Numerical accuracy

The existing CUDA implementation subtracts the row maximum before exponentiation. The benchmark uses float32 data.

The existing validator uses PyTorch softmax as its reference, absolute tolerance `1e-6`, and relative tolerance `1e-4`. It reports absolute and relative errors, failing element counts, and row-sum deviation. It also checks finite, nonnegative outputs.

TODO: Add randomized inputs, extreme-value cases, and precision comparisons. No correctness results have been recorded.
