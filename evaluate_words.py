"""Evaluate genuine, held-out word recordings without retraining.

python evaluate_words.py --data data_test --out results/word_test
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from asl.evaluation import (DEFAULT_MODEL, ROOT, atomic_json, audit_records, edit_counts,
                            inference_hashes, model_hashes, read_recording, replay_recording, sha256, wilson)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=ROOT / "data_test")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--train-data", type=Path, default=ROOT / "data_words")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "word_test")
    ap.add_argument("--allow-seen-signers", action="store_true")
    ap.add_argument("--pilot", action="store_true", help="explicitly label an incomplete test as a pilot")
    args = ap.parse_args()
    paths = sorted(args.data.rglob("*.npz"))
    if not paths:
        ap.error("No real test clips found. Record them first with collect_test.py. No score was computed.")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Output folder is not empty; choose a new --out to preserve previous evidence.")
    meta = json.loads((args.model_dir / "meta.json").read_text(encoding="utf-8"))
    classes = [label for label in meta["classes"] if label not in ("REST", "FINGERSPELL")]
    records = [read_recording(path, classes, allow_synthetic=args.pilot) for path in paths]
    audit = audit_records(records, meta, args.train_data, args.allow_seen_signers)
    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if manifest and manifest["model_hashes"] != model_hashes(args.model_dir):
        ap.error("Model changed since the test plan was created. Restore the frozen checkpoint.")
    if manifest and manifest["inference_hashes"] != inference_hashes():
        ap.error("Inference code changed since the test plan was created. Restore it before evaluating.")
    if not args.pilot:
        missing = sorted(set(classes) - {record["label"] for record in records})
        if missing:
            ap.error(f"Missing word classes: {missing}. Finish collection or use --pilot for a labelled pilot only.")
        if manifest and any(trial["status"] != "recorded" for trial in manifest["trials"]):
            ap.error("The frozen test plan is incomplete. Finish recording, or use --pilot for an explicit pilot.")
    if manifest:
        expected_paths = {trial["path"] for trial in manifest["trials"] if trial["status"] == "recorded"}
        found_paths = {path.relative_to(args.data).as_posix() for path in paths}
        if expected_paths != found_paths:
            ap.error("Recording files and manifest disagree; restore the complete recorded session.")
        for trial in manifest["trials"]:
            if trial["status"] == "recorded" and sha256(args.data / trial["path"]) != trial["sha256"]:
                ap.error(f"Recording changed after capture: {trial['path']}")
    import torch
    from asl.word_data import WordRecognizer
    torch.set_num_threads(1)
    recognizer = WordRecognizer("tcn", args.model_dir)
    rows = []
    confusion = {label: Counter() for label in classes}
    totals = Counter()
    for record in records:
        outputs = replay_recording(record, recognizer)
        correct = outputs == [record["label"]]
        counts = edit_counts([record["label"]], outputs)
        for key in ("substitutions", "deletions", "insertions", "reference_words", "errors"):
            totals[key] += counts[key]
        bucket = outputs[0] if len(outputs) == 1 else ("<NO_OUTPUT>" if not outputs else "<MULTIPLE_OUTPUTS>")
        confusion[record["label"]][bucket] += 1
        row = {"clip": record["path"].relative_to(args.data).as_posix(), "sha256": record["sha256"],
               "signer": record["signer"], "expected": record["label"],
               "outputs": json.dumps(outputs), "exact_correct": int(correct),
               "frames": len(record["right"]),
               "frames_with_hands": int(np.count_nonzero(record["right_ok"] | record["left_ok"])),
               "substitutions": counts["substitutions"], "deletions": counts["deletions"],
               "insertions": counts["insertions"]}
        rows.append(row)
        print(f"{len(rows):3}/{len(records)} {row['expected']:12} -> {outputs or ['<NO_OUTPUT>']}", flush=True)
    n = len(rows)
    correct = sum(row["exact_correct"] for row in rows)
    per_class = {}
    for label in classes:
        subset = [row for row in rows if row["expected"] == label]
        hits = sum(row["exact_correct"] for row in subset)
        per_class[label] = {"correct": hits, "total": len(subset),
                            "exact_output_rate": hits/len(subset) if subset else None}
    planned = len(manifest["trials"]) if manifest else None
    complete = all(trial["status"] == "recorded" for trial in manifest["trials"]) if manifest else None
    result = {"measurement": "recorded-landmark replay, one known-boundary word per clip; not live end-to-end accuracy",
              "created_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "status": ("SYNTHETIC VALIDATION ONLY" if any(r["synthetic"] for r in records) else
                         "PILOT, incomplete study" if args.pilot else "completed word test"),
              "synthetic_inputs_present": any(r["synthetic"] for r in records),
              "model_hashes": model_hashes(args.model_dir), "correct": correct, "total": n,
              "inference_hashes": inference_hashes(),
              "exact_output_rate": correct/n, "wilson_95": wilson(correct, n),
              "wer": totals["errors"]/totals["reference_words"], "edit_counts": dict(totals),
              "per_class": per_class, "all_word_classes_present": all(v["total"] for v in per_class.values()),
              "planned_trials": planned, "plan_complete": complete,
              "aborted_capture_attempts": len(manifest.get("aborted_attempts", [])) if manifest else None,
              "zero_hand_clips_retained": sum(row["frames_with_hands"] == 0 for row in rows),
              "audit": audit, "protocol": {"reset_between_clips": True, "boundary": "explicit end-of-clip flush",
                  "minimum_confidence_and_decoder": "unchanged release settings", "low_tracking_clips": "retained"}}
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    columns = classes + ["<NO_OUTPUT>", "<MULTIPLE_OUTPUTS>"]
    with (args.out / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream); writer.writerow(["expected / emitted"] + columns)
        writer.writerows([[label] + [confusion[label][guess] for guess in columns] for label in classes])
    atomic_json(args.out / "summary.json", result)
    lo, hi = result["wilson_95"]
    lines = [result["status"], result["measurement"],
             f"Exact output: {correct}/{n} = {100*correct/n:.1f}% (95% Wilson CI {100*lo:.1f}-{100*hi:.1f}%)",
             f"Replay WER: {100*result['wer']:.1f}%", f"Planned test complete: {complete}",
             f"All 21 word classes present: {result['all_word_classes_present']}",
             "Signer ID separation does not establish physical-person independence.",
             "See summary.json for training-overlap limitations, hashes and capture exclusions."]
    (args.out / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if not args.pilot:
        (args.out / "paper_row.tex").write_text(
            f"Words, TCN + decoder (keypoint replay) & {n} newly recorded clips & {100*correct/n:.1f} & "
            f"{100*lo:.1f}--{100*hi:.1f} \\\\\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
