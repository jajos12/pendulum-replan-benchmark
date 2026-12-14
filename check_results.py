"""Compare two recorded summaries, tolerating floating-point round-off only."""
import json
import math
import sys
from pathlib import Path


def check(a, b, name="$"):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            raise AssertionError(f"{name}: keys differ")
        for key in a:
            check(a[key], b[key], f"{name}.{key}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            raise AssertionError(f"{name}: lengths differ")
        for i, (x, y) in enumerate(zip(a, b)):
            check(x, y, f"{name}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        if not math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-11):
            raise AssertionError(f"{name}: {a!r} != {b!r}")
    elif a != b or type(a) is not type(b):
        raise AssertionError(f"{name}: {a!r} != {b!r}")


if __name__ == "__main__":
    first, second = (json.loads(Path(p).read_text()) for p in sys.argv[1:])
    check(first, second)
    print("Recorded summary reproduced.")
