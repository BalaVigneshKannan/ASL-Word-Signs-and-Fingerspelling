"""Reproduce the REVISED main word-results table from included real recordings.

python reproduce_main_results.py --out results/main_results_reproduction

This is not recovery of the old 52-clip test or retraining of historical letter
and How2Sign models. The revised main table contains only rerunnable word-test
results and an explicitly described constant-word reference baseline.
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from asl.evaluation import ROOT, atomic_json, wilson
from compare_word_tests import compare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results" / "main_results_reproduction")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        parser.error("Choose a fresh --out directory; previous results will not be overwritten.")
    subprocess.run([sys.executable, str(ROOT / "evaluate_words.py"), "--data", str(ROOT / "data_test"),
                    "--out", str(out / "word_test")], cwd=ROOT, check=True)
    summary = compare(ROOT / "results" / "word_test", out / "word_test")
    with (out / "word_test" / "predictions.csv").open(newline="", encoding="utf-8") as stream:
        predictions = list(csv.DictReader(stream))
    meta = json.loads((ROOT / "models" / "words_classroom_21" / "meta.json").read_text())
    constant_word = next(label for label in meta["classes"] if label not in ("REST", "FINGERSPELL"))
    baseline_correct = sum(row["expected"] == constant_word for row in predictions)
    n = summary["total"]
    baseline_ci = wilson(baseline_correct, n)
    rows = [
        {"method": f"Constant word ({constant_word})", "clips": n, "correct": baseline_correct,
         "exact_output_percent": 100*baseline_correct/n, "ci_low_percent": 100*baseline_ci[0],
         "ci_high_percent": 100*baseline_ci[1], "wer_percent": 100*(n-baseline_correct)/n,
         "scope": "descriptive constant-output reference; no training; first frozen vocabulary word"},
        {"method": "Frozen TCN + released decoder", "clips": n, "correct": summary["correct"],
         "exact_output_percent": 100*summary["exact_output_rate"],
         "ci_low_percent": 100*summary["wilson_95"][0], "ci_high_percent": 100*summary["wilson_95"][1],
         "wer_percent": 100*summary["wer"], "scope": summary["measurement"]},
    ]
    with (out / "main_table.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    tex = [r"\begin{tabular}{lrrrr}", r"Method & $N$ & Exact (\%) & 95\% CI & WER (\%) \\", r"\hline"]
    for row in rows:
        tex.append(f"{row['method']} & {n} & {row['exact_output_percent']:.1f} & "
                   f"{row['ci_low_percent']:.1f}--{row['ci_high_percent']:.1f} & {row['wer_percent']:.1f} \\\\")
    tex.append(r"\end{tabular}")
    (out / "main_table.tex").write_text("\n".join(tex)+"\n", encoding="utf-8")
    (out / "caption.txt").write_text(
        "Revised main word-results table. All 63 newly recorded keypoint clips are retained, three per sign. "
        "An output is correct only when its entire emitted sequence is the single expected word. "
        "Clip boundaries are known and flushed explicitly. Confidence intervals are clip-level Wilson intervals. "
        f"The descriptive reference always emits {constant_word}, the first word in the frozen vocabulary; "
        "it does not use test-set fitting and does not replace the unfinished planned SVM/MLP/TCN comparison. "
        "The constant reference was added after collection as a descriptive floor, not a preregistered experiment. "
        "These results are recorded-landmark replay, not live end-to-end accuracy or verified unseen-person performance.\n",
        encoding="utf-8")
    atomic_json(out / "reproduction_check.json", {
        "word_replay_matches_supplied_evidence": True, "main_table": rows,
        "historical_letter_experiments_reproduced": False,
        "historical_how2sign_experiment_reproduced": False,
        "scope": "revised main word-results table only; historical rows excluded from experimental reproduction claims"})
    for row in rows:
        print(f"{row['method']}: {row['correct']}/{n}, {row['exact_output_percent']:.1f}% exact, "
              f"{row['wer_percent']:.1f}% WER")
    print(f"Revised main table written to {out}")


if __name__ == "__main__":
    main()
