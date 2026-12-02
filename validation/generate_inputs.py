"""Generate softmax validation inputs.

Writes one float32 row-major .bin per test case into validation/test_data/
plus a manifest.json describing every case. The CUDA runner
(validation/run_cases.cu) and the checker (validation/validate_cases.py)
both work from that manifest.

Usage:
    python validation/generate_inputs.py
    python validation/generate_inputs.py --rows 32 --columns 7000 --seed 1234
"""

import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_ROWS = 32
DEFAULT_COLUMNS = 7000
DEFAULT_SEED = 1234

OUT_DIR = Path(__file__).resolve().parent / "test_data"
print(OUT_DIR)

def ramp(rows, columns, rng):
    """Every row holds 1, 2, ..., columns."""
    row = np.arange(1, columns + 1, dtype=np.float32)
    return np.tile(row, (rows, 1))


def random_values(rows, columns, rng):
    """Completely random values: standard normal scaled to a logit-like range."""
    return rng.normal(loc=0.0, scale=4.0, size=(rows, columns)).astype(np.float32)


def skewed_high(rows, columns, rng):
    """Very large positive values. exp(x) overflows float32 unless the
    row max is subtracted first, so a naive kernel returns inf/NaN here."""
    return rng.normal(loc=1.0e4, scale=3.0, size=(rows, columns)).astype(np.float32)


def skewed_low(rows, columns, rng):
    """Very large negative values. exp(x) underflows to 0 unless the row
    max is subtracted first, so a naive kernel returns 0/0 = NaN here."""
    return rng.normal(loc=-1.0e4, scale=3.0, size=(rows, columns)).astype(np.float32)

CASES = {
    "ramp_1_to_n": ramp,
    "random": random_values,
    "skewed_high": skewed_high,
    "skewed_low": skewed_low
}



def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--rows", type=int, default=DEFAULT_ROWS)
    parser.add_argument("--columns", type=int, default=DEFAULT_COLUMNS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    manifest = {"dtype": "float32/float64", "seed": args.seed, "cases": []}

    for name, make in CASES.items():
        data = make(args.rows, args.columns, rng)
        
        assert data.dtype == np.float32
        assert data.shape == (args.rows, args.columns)

        input_name = f"{name}_input.bin"
        data.tofile(args.out_dir / input_name)

        manifest["cases"].append(
            {
                "name": name,
                "rows": args.rows,
                "columns": args.columns,
                "input": input_name,
                "output": f"{name}_cuda_output.bin",
                "min": float(data.min()),
                "max": float(data.max()),
            }
        )
        print(
            f"{name:<14} {args.rows} x {args.columns}  "
            f"min={data.min():.4f}  max={data.max():.4f}  -> {input_name}"
        )

    manifest_path = args.out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"\nManifest: {manifest_path}")





if __name__ == "__main__":
    main()
