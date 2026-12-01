"""Compare measured CSVs from two runs, excluding wall-clock metadata.

python compare_studies.py results/decoder_study results/decoder_reproduction
"""
import argparse
import csv
import math
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("reproduction", type=Path)
    args = parser.parse_args()
    names = ("per_seed_results.csv", "summary.csv", "thresholds_per_seed.csv", "thresholds_summary.csv",
             "calibration_per_seed.csv", "calibration_summary.csv")
    for name in names:
        with (args.reference / name).open(encoding="utf-8", newline="") as f:
            left = list(csv.DictReader(f))
        with (args.reproduction / name).open(encoding="utf-8", newline="") as f:
            right = list(csv.DictReader(f))
        if len(left) != len(right):
            raise SystemExit(f"FAIL {name}: row counts differ")
        for index, (a, b) in enumerate(zip(left, right)):
            if a.keys() != b.keys():
                raise SystemExit(f"FAIL {name}: columns differ")
            for key in a:
                try:
                    equal = math.isclose(float(a[key]), float(b[key]), rel_tol=1e-12, abs_tol=1e-12)
                except ValueError:
                    equal = a[key] == b[key]
                if not equal:
                    raise SystemExit(f"FAIL {name}, row {index+1}, {key}: {a[key]} != {b[key]}")
        print(f"MATCH {name}: {len(left)} rows")


if __name__ == "__main__":
    main()
