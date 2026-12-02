"""
Generate softmax benchmark inputs for CPU/GPU testing.

ROWS vary, COLUMNS stay fixed. This mimics LLM attention softmax, where
sequence length >> head dimension.

Output layout:
    test_CPU_GPU/
        32/random_32_r{rows}_c{cols}.bin
        64/random_64_r{rows}_c{cols}.bin
        manifest.json

Binary format: raw, row-major (C order), little-endian, no header.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "test_CPU_GPU"
DEFAULT_ROWS = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
DEFAULT_COLUMNS = 256
DEFAULT_SEED = 1234
LOC, SCALE = 0.0, 4.0

# Explicit little-endian dtypes so the C/CUDA side reads them predictably
PRECISIONS = {
    "32": np.dtype("<f4"),
    "64": np.dtype("<f8"),
}


def generate_base(rows: int, cols: int, seed: int) -> np.ndarray:
    """One float64 sample per (rows, cols). Seeded per shape, so every
    file is reproducible no matter which other shapes are generated."""
    rng = np.random.default_rng([seed, rows, cols])
    return rng.normal(loc=LOC, scale=SCALE, size=(rows, cols))


def sha256_of(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def make_dirs(out_dir: Path) -> dict:
    dirs = {}
    for bits in PRECISIONS:
        d = out_dir / bits
        d.mkdir(parents=True, exist_ok=True)
        dirs[bits] = d
    return dirs


def write_case(base: np.ndarray, bits: str, out_dir: Path, root: Path) -> dict:
    dtype = PRECISIONS[bits]
    data = np.ascontiguousarray(base.astype(dtype))
    assert data.dtype == dtype, f"dtype mismatch: {data.dtype} != {dtype}"

    rows, cols = data.shape
    fname = f"random_{bits}_r{rows}_c{cols}.bin"
    fpath = out_dir / fname
    data.tofile(fpath)

    expected_bytes = rows * cols * dtype.itemsize
    actual_bytes = fpath.stat().st_size
    assert actual_bytes == expected_bytes, (
        f"{fname}: wrote {actual_bytes} B, expected {expected_bytes} B"
    )

    return {
        "file": fpath.relative_to(root).as_posix(),
        "precision": f"fp{bits}",
        "dtype": dtype.str,  # '<f4' / '<f8'
        "rows": rows,
        "cols": cols,
        "shape": [rows, cols],
        "elements": rows * cols,
        "bytes": actual_bytes,
        "sha256": sha256_of(data),
        "stats": {
            "min": float(data.min()),
            "max": float(data.max()),
            "mean": float(data.mean()),
            "std": float(data.std()),
        },
    }


def write_manifest(root: Path, entries: list, args) -> Path:
    manifest = {
        "description": "Softmax CPU/GPU benchmark inputs; rows vary, cols fixed",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generator": {
            "numpy_version": np.__version__,
            "distribution": "normal",
            "loc": LOC,
            "scale": SCALE,
            "seed": args.seed,
            "seed_scheme": "default_rng([seed, rows, cols]); fp32 = fp64 sample cast down",
        },
        "format": {
            "layout": "row-major (C order)",
            "endianness": "little",
            "header": None,
        },
        "rows": args.rows,
        "cols": args.cols,
        "precisions": list(PRECISIONS.keys()),
        "count": len(entries),
        "files": entries,
    }
    path = root / "manifest.json"
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)
    return path


def parse_args():
    p = argparse.ArgumentParser(description="Generate softmax benchmark inputs.")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--rows", type=int, nargs="+", default=DEFAULT_ROWS)
    p.add_argument("--cols", type=int, default=DEFAULT_COLUMNS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return p.parse_args()


def main():
    args = parse_args()
    root = args.out_dir.resolve()
    dirs = make_dirs(root)

    entries = []
    for rows in args.rows:
        base = generate_base(rows, args.cols, args.seed)
        for bits, d in dirs.items():
            entry = write_case(base, bits, d, root)
            entries.append(entry)
            print(f"  wrote {entry['file']:<40} {entry['bytes']:>12,} B")

    manifest_path = write_manifest(root, entries, args)
    print(f"\n{len(entries)} files written. Manifest: {manifest_path}")


if __name__ == "__main__":
    main()