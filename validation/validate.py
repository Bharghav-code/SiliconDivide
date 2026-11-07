
import numpy as np
import torch

ROWS = 256
COLS = 7000

ATOL = 1e-6
RTOL = 1e-4

# Load matrices produced by the CUDA executable
x = np.fromfile("input.bin", dtype=np.float32)
cuda_output = np.fromfile("cuda_output.bin", dtype=np.float32)

assert x.size == ROWS * COLS
assert cuda_output.size == ROWS * COLS

x = x.reshape(ROWS, COLS)
cuda_output = cuda_output.reshape(ROWS, COLS)

# Compute reference Softmax
device = "cuda" if torch.cuda.is_available() else "cpu"

x_torch = torch.from_numpy(x).to(device)
reference = torch.softmax(x_torch, dim=1)
reference = reference.cpu().numpy()

# Numerical errors
abs_error = np.abs(cuda_output - reference)
rel_error = abs_error / np.maximum(np.abs(reference), 1e-8)

# Tolerance test
tolerance = ATOL + RTOL * np.abs(reference)
failures = abs_error > tolerance

# Row-wise validation
row_sums = cuda_output.sum(axis=1, dtype=np.float64)

worst_index = np.unravel_index(
    np.argmax(abs_error), abs_error.shape
)

print("====== SOFTMAX CORRECTNESS ======")
print(f"Shape: {ROWS} x {COLS}")
print(f"Reference device: {device}")
print(f"Max absolute error: {abs_error.max():.9e}")
print(f"Mean absolute error: {abs_error.mean():.9e}")
print(f"Max relative error: {rel_error.max():.9e}")
print(f"Failed elements: {failures.sum()} / {x.size}")
print(f"Max row-sum deviation: {np.max(np.abs(row_sums - 1)):.9e}")

r, c = worst_index
print(f"\nWorst element: row={r}, col={c}")
print(f"CUDA output: {cuda_output[r, c]:.9e}")
print(f"PyTorch:     {reference[r, c]:.9e}")

valid = (
    np.isfinite(cuda_output).all()
    and (cuda_output >= 0).all()
    and np.allclose(row_sums, 1.0, atol=ATOL, rtol=RTOL)
    and not failures.any()
)

print("\nRESULT:", "PASS" if valid else "FAIL")
