"""Compare a fresh keypoint replay with the supplied evidence."""
import argparse
import csv
import json
from pathlib import Path


def compare(reference, reproduction):
    reference, reproduction = Path(reference), Path(reproduction)
    for name in ("predictions.csv", "confusion_matrix.csv"):
        with (reference / name).open(newline="", encoding="utf-8") as stream:
            a = list(csv.reader(stream))
        with (reproduction / name).open(newline="", encoding="utf-8") as stream:
            b = list(csv.reader(stream))
        if a != b:
            raise ValueError(f"{name} differs from the supplied replay")
    a = json.loads((reference / "summary.json").read_text())
    b = json.loads((reproduction / "summary.json").read_text())
    keys = ("measurement", "status", "synthetic_inputs_present", "model_hashes", "inference_hashes",
            "correct", "total", "exact_output_rate", "wilson_95", "wer", "edit_counts", "per_class",
            "all_word_classes_present", "planned_trials", "plan_complete", "zero_hand_clips_retained")
    for key in keys:
        if a[key] != b[key]:
            raise ValueError(f"Summary field {key} differs from the supplied replay")
    print(f"MATCH: all {a['total']} clip hashes, emitted sequences, edit counts and summary metrics")
    return a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("reproduction", type=Path)
    args = parser.parse_args()
    compare(args.reference, args.reproduction)


if __name__ == "__main__":
    main()
