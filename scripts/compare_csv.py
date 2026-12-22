"""Compare two trajectory CSVs column by column with a tolerance.

By default only the columns that never change between stages are compared
(t and the true_* columns), so extra columns such as dr_* or ekf_* are fine.

Usage (from the project root):
    python3 scripts/compare_csv.py results/run.csv tests/data/expected_run.csv
    python3 scripts/compare_csv.py a.csv b.csv --columns t,true_x,dr_x
"""
import argparse
import sys

import pandas as pd

TOLERANCE = 1e-5  # CSV values are printed with 6 decimals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("actual")
    parser.add_argument("expected")
    parser.add_argument("--columns", default="t,true_x,true_y,true_theta",
                        help="comma-separated columns to compare")
    args = parser.parse_args()

    columns = [c.strip() for c in args.columns.split(",")]
    actual = pd.read_csv(args.actual)
    expected = pd.read_csv(args.expected)

    for name, df in (("actual", actual), ("expected", expected)):
        missing = [c for c in columns if c not in df.columns]
        if missing:
            print(f"{name} file is missing columns: {missing}")
            return 1
    actual = actual[columns]
    expected = expected[columns]
    if len(actual) != len(expected):
        print(f"Row counts differ: {len(actual)} vs {len(expected)}")
        return 1

    diff = (actual - expected).abs()
    worst = diff.max()
    print("Largest difference per column:")
    print(worst.to_string())

    bad = diff[(diff > TOLERANCE).any(axis=1)]
    if bad.empty:
        print(f"\nMATCH: all {len(actual)} rows agree within {TOLERANCE}")
        return 0

    first = bad.index[0]
    print(f"\nMISMATCH: {len(bad)} rows differ; first at row {first} (t = {expected.t[first]})")
    print("actual:  ", actual.iloc[first].to_dict())
    print("expected:", expected.iloc[first].to_dict())
    return 1


if __name__ == "__main__":
    sys.exit(main())
