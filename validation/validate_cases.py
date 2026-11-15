"""Check the CUDA softmax against torch.softmax for every generated test case.

Reads validation/test_data/manifest.json (written by generate_inputs.py).
With --runner, it first calls the compiled CUDA runner on each input to
produce the CUDA outputs; without it, the outputs must already exist.

Usage (from the repo root):
    python validation/validate_cases.py --runner build/gpu/run_cases
    python validation/validate_cases.py            # outputs already on disk
    python validation/validate_cases.py --case skewed_high
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ATOL = 1e-6
RTOL = 1e-4

DATA_DIR = Path(__file__).resolve().parent / "test_data"


def run_cuda(runner, input_path, output_path, rows, columns):
    cmd = [str(runner), str(input_path), str(output_path), str(rows), str(columns)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        raise RuntimeError(f"CUDA runner failed: {' '.join(cmd)}")


def check_case(case, data_dir, runner, device, atol, rtol):
    name = case["name"]
    rows = case["rows"]
    columns = case["columns"]
    input_path = data_dir / case["input"]
    output_path = data_dir / case["output"]

    print(f"====== {name} ({rows} x {columns}) ======")

    if runner is not None:
        run_cuda(runner, input_path, output_path, rows, columns)

    if not output_path.exists():
        print(f"Missing CUDA output: {output_path}")
        print("RESULT: FAIL\n")
        return False

    x = np.fromfile(input_path, dtype=np.float32)
    cuda_output = np.fromfile(output_path, dtype=np.float32)

    if x.size != rows * columns or cuda_output.size != rows * columns:
        print(
            f"Size mismatch: input={x.size}, output={cuda_output.size}, "
            f"expected={rows * columns}"
        )
        print("RESULT: FAIL\n")
        return False

    x = x.reshape(rows, columns)
    cuda_output = cuda_output.reshape(rows, columns)

    reference = torch.softmax(torch.from_numpy(x).to(device), dim=1).cpu().numpy()

    finite = bool(np.isfinite(cuda_output).all())
    non_negative = bool((cuda_output >= 0).all())

    print(f"Input range: [{x.min():.6g}, {x.max():.6g}]")
    print(f"All finite: {finite}")
    print(f"All non-negative: {non_negative}")

    if not finite:
        bad = int((~np.isfinite(cuda_output)).sum())
        print(f"Non-finite elements: {bad} / {x.size}")
        print("RESULT: FAIL\n")
        return False

    abs_error = np.abs(cuda_output - reference)
    rel_error = abs_error / np.maximum(np.abs(reference), 1e-8)
    failures = abs_error > (atol + rtol * np.abs(reference))

    row_sums = cuda_output.sum(axis=1, dtype=np.float64)
    row_sum_dev = np.max(np.abs(row_sums - 1.0))

    r, c = np.unravel_index(np.argmax(abs_error), abs_error.shape)

    print(f"Max absolute error: {abs_error.max():.9e}")
    print(f"Mean absolute error: {abs_error.mean():.9e}")
    print(f"Max relative error: {rel_error.max():.9e}")
    print(f"Failed elements: {int(failures.sum())} / {x.size}")
    print(f"Max row-sum deviation: {row_sum_dev:.9e}")
    print(
        f"Worst element: row={r}, col={c}  "
        f"CUDA={cuda_output[r, c]:.9e}  PyTorch={reference[r, c]:.9e}"
    )

    valid = (
        non_negative
        and np.allclose(row_sums, 1.0, atol=atol, rtol=rtol)
        and not failures.any()
    )

    print("RESULT:", "PASS" if valid else "FAIL")
    print()
    return bool(valid)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--runner",
        type=Path,
        default=None,
        help="compiled validation/run_cases.cu binary; if given, it is run "
        "on every case before checking",
    )
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--case", action="append", help="only run this case (repeatable)")
    parser.add_argument("--atol", type=float, default=ATOL)
    parser.add_argument("--rtol", type=float, default=RTOL)
    args = parser.parse_args()

    manifest_path = args.data_dir / "manifest.json"
    if not manifest_path.exists():
        sys.exit(f"{manifest_path} not found. Run validation/generate_inputs.py first.")

    cases = json.loads(manifest_path.read_text())["cases"]
    if args.case:
        known = {case["name"] for case in cases}
        unknown = set(args.case) - known
        if unknown:
            sys.exit(f"Unknown case(s): {sorted(unknown)}. Available: {sorted(known)}")
        cases = [case for case in cases if case["name"] in args.case]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Reference device: {device}")
    print(f"Tolerance: atol={args.atol}, rtol={args.rtol}\n")

    results = {}
    for case in cases:
        results[case["name"]] = check_case(
            case, args.data_dir, args.runner, device, args.atol, args.rtol
        )

    print("====== SUMMARY ======")
    for name, passed in results.items():
        print(f"{name:<14} {'PASS' if passed else 'FAIL'}")

    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
