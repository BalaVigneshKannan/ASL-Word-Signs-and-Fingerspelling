"""Write paper replacement notes from newly measured simulation outputs."""

import json
from pathlib import Path


def write_updates(out, config, main, thresholds, calibration):
    lines = ["PAPER CHANGES REQUIRED - RECONSTRUCTED STUDY", "",
             "These are NEW synthetic experiments, not recovery of the lost script or recordings.",
             "The revised documents are included under paper/; these notes record the source results and interpretation.", "",
             "1. LOST WORD TEST (abstract, contribution 2, Table 3, Results, Discussion, Limitations, Conclusion)",
             "Remove 35/52, 67.3%, its Wilson interval 53.8-78.5%, and 35/49 / 71.4% without WHAT.",
             "The old claim that WHAT failed all three trials is also unsupported after the records were lost.",
             "Do not replace them with a synthetic score. Record the new test first.",
             "Until then, write: 'A fresh held-out word evaluation is pending; no reproducible word-test score is reported.'",
             "After evaluate_words.py runs, use its exact numerator, denominator, Wilson interval and per-class counts.",
             "Call that result 'recorded-landmark replay exact-output rate', not live end-to-end accuracy.",
             "The evaluator supplies known clip boundaries and flushes the decoder at each boundary.",
             "Do not call the test signer-disjoint unless the team verifies physical-person independence.", "",
             "2. REPLACE FIGURE 3 AND TABLE 5", "Use figure3_rebuilt.pdf and table5_rebuilt.tex from this directory.",
             "All old decoder percentages in the abstract, Sec. 5, Sec. 6 and conclusion must be removed or replaced.",
             "Do not keep old insertion bounds, deletion ranges, threshold effects or overconfidence comparisons.", "",
             "Suggested methods text:",
             f"'We reconstructed a synthetic decoder study using {len(config['seeds'])} fixed seeds and "
             f"{config['sentences_per_seed']} sentences per seed and condition. Sentences contain 3-5 non-identical "
             "adjacent word labels, with each sign lasting 36-54 frames. We use a causal 40-frame window, "
             "12-18-frame hands-down gaps or 4-8-frame visible transitions, stationary AR(1) logit noise "
             "with rho=0.9, and a per-sentence systematic word-confusion probability of 1/7. "
             "A word is the window target only when it fills at least 60% of that window; otherwise the target is REST. "
             "The clean pure-window target probability is 0.9 + 0.1/22 = 0.904545. "
             "We score window-target accuracy over all frames, including REST boundaries. "
             "WER is pooled within seed; reported means and sample standard deviations are across seeds. "
             "This controlled study uses simulated probabilities and does not measure recognition on live signing.'", "",
             "Figure 3 caption:",
             f"'Reconstructed decoder study ({len(config['seeds'])} seeds x {config['sentences_per_seed']} sentences "
             "per setting). (a) Hands-down gaps; (b) visible short transitions; bands show one sample standard "
             "deviation across seeds. Run-length, commit-only and full-release decoders use identical input streams. "
             "Frame-argmax results are supplied separately in summary.csv to keep these panels readable. "
             "(c) Pooled substitution, deletion and insertion rates at the sampled noise level whose mean "
             "window-target accuracy is closest to 60% in the hands-down condition. These are simulated results.'", "",
             "New measured comparison rows (means across seeds; percentages):"]
    for scenario in ("pauses", "continuous"):
        candidates = [r for r in main if r["scenario"] == scenario and r["method"] == "release"]
        chosen = min(candidates, key=lambda r: abs(r["window_accuracy_mean"]-.6))
        sigma = chosen["noise_sigma"]
        lines.append(f"  {scenario}: noise sigma={sigma:g}, window-target accuracy={100*chosen['window_accuracy_mean']:.2f}%")
        for row in main:
            if row["scenario"] == scenario and row["noise_sigma"] == sigma:
                lines.append(f"    {row['method']}: WER {100*row['wer_mean']:.2f}% +/- {100*row['wer_std']:.2f} percentage points")
        calibrated = next(r for r in calibration if r["scenario"] == scenario)
        lines.append(f"    Full release after temperature scaling: WER {100*calibrated['wer_mean']:.2f}% "
                     f"+/- {100*calibrated['wer_std']:.2f}; instantaneous argmax is unchanged.")
    pause_rows = [r for r in main if r["scenario"] == "pauses" and r["method"] == "release"]
    selected = min(pause_rows, key=lambda r: abs(r["window_accuracy_mean"]-.6))
    same_setting = {r["method"]: r for r in main if r["scenario"] == "pauses"
                    and r["noise_sigma"] == selected["noise_sigma"]}
    t35 = next(r for r in thresholds if r["sweep"] == "segment" and r["threshold"] == .35)
    t45 = next(r for r in thresholds if r["sweep"] == "segment" and r["threshold"] == .45)
    lines += ["", "Suggested replacement results/discussion paragraph:",
              f"'At {100*selected['window_accuracy_mean']:.1f}% mean window-target accuracy with hands-down gaps, "
              f"the reconstructed study gives {100*selected['wer_mean']:.1f}% WER for full release and "
              f"{100*same_setting['run8']['wer_mean']:.1f}% for the run-length baseline. The mean difference "
              "is small relative to seed variation; this run does not reproduce the old claim of a large WER "
              f"gap between those methods. Commit-only decoding gives {100*same_setting['commit_only']['wer_mean']:.1f}% "
              "WER under these short-sign, window-mixture assumptions. Lowering the segment threshold from "
              f"0.45 to 0.35 changes WER from {100*t45['wer_mean']:.1f}% to {100*t35['wer_mean']:.1f}%, "
              f"deletions from {t45['deletions_per100_mean']:.1f} to {t35['deletions_per100_mean']:.1f}, and "
              f"substitutions from {t45['substitutions_per100_mean']:.1f} to {t35['substitutions_per100_mean']:.1f} "
              "per 100 reference words. These are properties of the explicit synthetic model; changing the "
              "deployed threshold requires separate validation on real held-out recordings.'"]
    lines += ["", "Table 5 caption:",
              "'Reconstructed segment-threshold sensitivity in the hands-down condition, at the sampled "
              "noise level closest to 60% mean window-target accuracy. S, D, I and WER are errors per "
              "100 reference words, averaged across seeds. SD is the sample standard deviation of WER "
              "in percentage points. Threshold 0.45 is the unchanged released setting.'", "",
              "3. CORRECT THE LABEL-SMOOTHING INTERPRETATION",
              "0.904545 is the smoothed training target for the correct class, not a hard maximum confidence.",
              "Temperature scaling is a synthetic confidence ablation; it is not validation of a trained classifier's calibration.",
              "Do not conclude that label smoothing inevitably makes the fast commit path fail in all real deployments.", "",
              "4. KEEP REAL AND SYNTHETIC EVIDENCE SEPARATE",
              "The saved historical letter/How2Sign logs were not rerun by this reconstruction.",
              "The missing planned SVM/MLP/TCN signer-disjoint word comparison remains uncompleted.",
              "The live webcam demonstration remains a separate required test on the team's presentation laptop.",
              "No model was retrained and no new human word-test accuracy has been invented."]
    word_path = Path(__file__).resolve().parent / "results" / "word_test" / "summary.json"
    if word_path.exists():
        word = json.loads(word_path.read_text(encoding="utf-8"))
        if word.get("plan_complete") and not word.get("synthetic_inputs_present"):
            start = lines.index("1. LOST WORD TEST (abstract, contribution 2, Table 3, Results, Discussion, Limitations, Conclusion)")
            stop = lines.index("2. REPLACE FIGURE 3 AND TABLE 5")
            lo, hi = word["wilson_95"]
            lines[start:stop] = [
                "1. COMPLETED NEW WORD TEST (replace old word claims throughout the paper)",
                f"The new test is complete: {word['correct']}/{word['total']} exact outputs = "
                f"{100*word['exact_output_rate']:.1f}%; 95% Wilson interval {100*lo:.1f}-{100*hi:.1f}%.",
                f"Recorded-landmark replay WER is {100*word['wer']:.1f}%.",
                "All 63 new clips and their manifest are included in data_test; predictions and audits are in results/word_test.",
                "Replace the lost 35/52 = 67.3% result and its old interval, including the old without-WHAT row.",
                "Use results/main_results/main_table.tex for the revised reproducible main word-results table.",
                "See results/word_test/paper_update.txt for the new methods/results paragraph and per-word observations.",
                "This is keypoint replay with known clip boundaries, not live end-to-end accuracy.",
                "Physical-person independence still requires team confirmation; historical training recordings are absent.",
                "Historical letter and How2Sign numbers must be marked as archived logs or moved to a separate historical table.",
                "Their old experimental rows are not reproduced without their original data; do not present log parsing as rerunning them.", ""]
    (out / "paper_update.txt").write_text("\n".join(lines)+"\n", encoding="utf-8")
