"""
Show the tensor data types stored in one or more .safetensors files.

Usage:
  python check_safetensors_dtype.py <file.safetensors>
  python check_safetensors_dtype.py <model_folder>     # checks every *.safetensors inside
"""
import glob
import os
import sys

from safetensors import safe_open


def dtypes_in_file(path):
    """Return {dtype_name: tensor_count} for one file, without loading tensor data."""
    counts = {}
    with safe_open(path, framework="pt") as f:
        for name in f.keys():
            dtype = f.get_slice(name).get_dtype()  # reads the header only
            counts[dtype] = counts.get(dtype, 0) + 1
    return counts


def main():
    if len(sys.argv) < 2:
        print(__doc__.strip())
        sys.exit(1)

    target = sys.argv[1]
    if os.path.isdir(target):
        files = sorted(glob.glob(os.path.join(target, "*.safetensors")))
        if not files:
            sys.exit(f"No .safetensors files found in: {target}")
    elif os.path.isfile(target):
        files = [target]
    else:
        sys.exit(f"Path not found: {target}")

    all_dtypes = set()
    for path in files:
        counts = dtypes_in_file(path)
        all_dtypes.update(counts)
        print(f"File: {path}")
        for dtype, n in sorted(counts.items()):
            print(f"  {dtype}: {n} tensors")

    print("\nAll dtypes:", sorted(all_dtypes))


if __name__ == "__main__":
    main()
