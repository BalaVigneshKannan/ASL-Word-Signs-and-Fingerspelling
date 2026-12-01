"""RECONSTRUCTED synthetic decoder study, not recovery of the lost experiment.

python decoder_study.py
python decoder_study.py --sentences 10 --seeds 0 1 --out results/decoder_quick

No real recordings or training. Classifier probabilities are explicitly simulated.
All decoder variants use paired sentences and noise; thresholds are not fitted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
from importlib.metadata import version
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from asl.evaluation import DEFAULT_MODEL, ROOT, atomic_json, edit_counts, sha256
from asl.word_data import SentenceDecoder
from asl import words_config as wc

METHODS = ("argmax", "run8", "commit_only", "release")
NAMES = {"argmax": "Frame argmax", "run8": "Run >= 8", "commit_only": "Commit only", "release": "Full release"}


class CommitOnly(SentenceDecoder):
    def _end_segment(self):
        self.last = None
        self.cand, self.count = None, 0
        self._reset_segment()
        return None


def probability_stream(logits, temperature=1.0):
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    values = np.exp(scaled)
    return values / values.sum(axis=1, keepdims=True)


def sentence_stream(classes, seed, sentence_index, scenario, config):
    """Causal 40-frame label mixtures with explicit transition assumptions."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, sentence_index, 8461]))
    k = len(classes)
    rest = classes.index("REST")
    word_ids = [i for i, label in enumerate(classes) if label not in wc.NON_WORDS]
    reference = []
    for _ in range(int(rng.integers(3, 6))):
        choices = [i for i in word_ids if not reference or i != reference[-1]]
        reference.append(int(rng.choice(choices)))
    durations = rng.integers(36, 55, size=len(reference))
    pause_gaps = rng.integers(12, 19, size=len(reference)-1)
    continuous_gaps = rng.integers(4, 9, size=len(reference)-1)
    confusion = {}
    for word in word_ids:
        if rng.random() < config["systematic_confusion_probability"]:
            confusion[word] = int(rng.choice([other for other in word_ids if other != word]))
    timeline, visible = [rest]*40, [False]*40
    for index, (word, duration) in enumerate(zip(reference, durations)):
        timeline.extend([word]*int(duration)); visible.extend([True]*int(duration))
        if index < len(reference)-1:
            gap = int(pause_gaps[index] if scenario == "pauses" else continuous_gaps[index])
            timeline.extend([rest]*gap); visible.extend([scenario == "continuous"]*gap)
    timeline.extend([rest]*40); visible.extend([False]*40)
    labels = np.asarray(timeline)
    onehot = np.eye(k, dtype=np.float64)[labels]
    # Pretend the camera was at REST before the sequence started.
    prefix = np.repeat(np.eye(k)[rest][None], 39, axis=0)
    cumulative = np.vstack([np.zeros((1, k)), np.cumsum(np.vstack([prefix, onehot]), axis=0)])
    fractions = (cumulative[40:] - cumulative[:-40]) / 40
    dominant = fractions[:, word_ids].argmax(axis=1)
    truth = np.asarray(word_ids)[dominant]
    word_share = fractions[np.arange(len(labels)), truth]
    truth[word_share < .6] = rest
    probabilities = (1-config["label_smoothing"])*fractions + config["label_smoothing"]/k
    transition = truth == rest
    probabilities[transition] = config["label_smoothing"]/k
    probabilities[transition, rest] += 1-config["label_smoothing"]
    for word, wrong in confusion.items():
        positions = np.flatnonzero(truth == word)
        probabilities[positions, word], probabilities[positions, wrong] = (
            probabilities[positions, wrong].copy(), probabilities[positions, word].copy())
    logits = np.log(probabilities)
    noise_rng = np.random.default_rng(np.random.SeedSequence([seed, sentence_index, 9473, scenario == "continuous"]))
    innovations = noise_rng.normal(size=logits.shape)
    noise = np.empty_like(innovations)
    noise[0] = innovations[0]
    rho = config["ar1_rho"]
    for t in range(1, len(noise)):
        noise[t] = rho*noise[t-1] + math.sqrt(1-rho*rho)*innovations[t]
    return {"reference": [classes[i] for i in reference], "truth": truth,
            "visible": np.asarray(visible), "logits": logits, "noise": noise}


def decode(probabilities, visible, classes, segment_threshold=.45, commit_threshold=.85, methods=METHODS):
    decoders = {}
    if "release" in methods:
        decoders["release"] = SentenceDecoder(classes)
    if "commit_only" in methods:
        decoders["commit_only"] = CommitOnly(classes)
    for decoder in decoders.values():
        decoder.SEGMENT_THRESHOLD = segment_threshold
    previous_commit = wc.COMMIT_THRESHOLD
    wc.COMMIT_THRESHOLD = commit_threshold
    result = {method: [] for method in methods}
    runs = {method: [None, 0, False] for method in ("argmax", "run8") if method in methods}
    top = probabilities.argmax(axis=1)
    try:
        for frame, (p, hands, index) in enumerate(zip(probabilities, visible, top)):
            label = classes[int(index)]
            for method, state in runs.items():
                if not hands or label in wc.NON_WORDS:
                    state[:] = [None, 0, False]
                else:
                    if state[0] != label:
                        state[:] = [label, 0, False]
                    state[1] += 1
                    if state[1] >= (1 if method == "argmax" else 8) and not state[2]:
                        result[method].append(label)
                        state[2] = True
            for method, decoder in decoders.items():
                word = decoder.update(p, bool(hands), frame/30)
                if word and word != ".":
                    result[method].append(word)
        for method, decoder in decoders.items():
            word = decoder.update(None, False, len(probabilities)/30)
            if word and word != ".":
                result[method].append(word)
    finally:
        wc.COMMIT_THRESHOLD = previous_commit
    return result


def evaluate(streams, classes, sigma, temperature=1.0, segment=.45, commit=.85, methods=METHODS):
    totals = {method: dict(substitutions=0, deletions=0, insertions=0, reference_words=0) for method in methods}
    good_frames = frame_count = 0
    digest = hashlib.sha256()
    for stream in streams:
        logits = stream["logits"] + sigma*stream["noise"]
        probabilities = probability_stream(logits, temperature)
        good_frames += int(np.count_nonzero(probabilities.argmax(axis=1) == stream["truth"]))
        frame_count += len(probabilities)
        output = decode(probabilities, stream["visible"], classes, segment, commit, methods)
        digest.update(json.dumps([stream["reference"], output], sort_keys=True).encode())
        for method in methods:
            counts = edit_counts(stream["reference"], output[method])
            for key in totals[method]:
                totals[method][key] += counts[key]
    rows = []
    for method, counts in totals.items():
        n = counts["reference_words"]
        rows.append({"method": method, "noise_sigma": float(sigma), "temperature": temperature,
                     "window_accuracy": good_frames/frame_count, "scored_frames": frame_count,
                     **counts, "wer": sum(counts[key] for key in ("substitutions", "deletions", "insertions"))/n,
                     "output_digest": digest.hexdigest()})
    return rows


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def summarize(rows, keys):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in keys), []).append(row)
    summaries = []
    for values, group in groups.items():
        result = dict(zip(keys, values))
        for metric in ("window_accuracy", "wer"):
            observations = [row[metric] for row in group]
            result[metric+"_mean"] = float(np.mean(observations))
            result[metric+"_std"] = float(np.std(observations, ddof=1)) if len(group)>1 else 0.0
        for metric in ("substitutions", "deletions", "insertions"):
            result[metric+"_per100_mean"] = float(np.mean([100*row[metric]/row["reference_words"] for row in group]))
        result["seeds"] = len(group)
        summaries.append(result)
    return summaries


def plot_results(out, main_summary, sensitivity_summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False})
    colors = {"run8": "#15836C", "commit_only": "#C08012", "release": "#246DC1"}
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), layout="constrained")
    for ax, scenario in zip(axes[:2], ("pauses", "continuous")):
        for method in ("run8", "commit_only", "release"):
            subset = sorted([row for row in main_summary if row["scenario"] == scenario and row["method"] == method],
                            key=lambda row: row["window_accuracy_mean"])
            x = np.array([100*row["window_accuracy_mean"] for row in subset])
            y = np.array([100*row["wer_mean"] for row in subset])
            sd = np.array([100*row["wer_std"] for row in subset])
            ax.plot(x, y, marker="o", markersize=2.3, linewidth=1.2, color=colors[method], label=NAMES[method])
            ax.fill_between(x, np.maximum(0, y-sd), y+sd, color=colors[method], alpha=.12)
        ax.set(title="(a) Hands-down gaps" if scenario == "pauses" else "(b) Visible transitions",
               xlabel="Window-target accuracy (%)", ylabel="Sentence WER (%)")
        ax.grid(axis="y", alpha=.18)
        ax.set_ylim(bottom=0)
    candidates = [row for row in main_summary if row["scenario"] == "pauses" and row["method"] == "release"]
    chosen = min(candidates, key=lambda row: abs(row["window_accuracy_mean"]-.6))["noise_sigma"]
    selected = {row["method"]: row for row in main_summary if row["scenario"] == "pauses" and row["noise_sigma"] == chosen}
    methods = ("run8", "commit_only", "release")
    bottom = np.zeros(3)
    for metric, label, color in (("substitutions", "Substitution", "#467EBC"),
                                  ("deletions", "Deletion", "#D79739"),
                                  ("insertions", "Insertion", "#8E6BA8")):
        values = np.array([selected[method][metric+"_per100_mean"] for method in methods])
        axes[2].bar(range(3), values, bottom=bottom, color=color, label=label, width=.62)
        bottom += values
    axes[2].set(xticks=range(3), xticklabels=["Run >= 8", "Commit\nonly", "Full\nrelease"],
                ylabel="Errors per 100 reference words", title=f"(c) Errors at {100*selected['release']['window_accuracy_mean']:.1f}% accuracy")
    axes[0].legend(fontsize=6.5, loc="best")
    axes[2].legend(fontsize=6.5, loc="best")
    fig.savefig(out / "figure3_rebuilt.pdf", bbox_inches="tight")
    fig.savefig(out / "figure3_rebuilt.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), layout="constrained")
    for ax, kind, xlabel in zip(axes, ("segment", "commit"), ("Segment threshold (pauses)", "Commit threshold (continuous)")):
        rows = sorted([row for row in sensitivity_summary if row["sweep"] == kind], key=lambda row: row["threshold"])
        ax.errorbar([row["threshold"] for row in rows], [100*row["wer_mean"] for row in rows],
                    yerr=[100*row["wer_std"] for row in rows], marker="o", capsize=3, color="#246DC1")
        ax.set(xlabel=xlabel, ylabel="Sentence WER (%)")
        ax.grid(axis="y", alpha=.18)
    fig.savefig(out / "threshold_sensitivity.pdf", bbox_inches="tight")
    fig.savefig(out / "threshold_sensitivity.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sentences", type=int, default=200, help="sentences per seed and scenario")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--noise", type=float, nargs="+", default=[0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4])
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "decoder_study")
    args = ap.parse_args()
    if args.sentences < 1 or len(set(args.seeds)) != len(args.seeds) or any(seed < 0 for seed in args.seeds):
        ap.error("Use positive --sentences and unique nonnegative seeds.")
    if any(noise < 0 for noise in args.noise) or len(set(args.noise)) != len(args.noise):
        ap.error("Noise levels must be unique and nonnegative.")
    if args.out.exists() and any(args.out.iterdir()):
        ap.error("Output directory is not empty. Choose a new --out to preserve previous runs.")
    args.out.mkdir(parents=True, exist_ok=True)
    classes = json.loads((args.model_dir / "meta.json").read_text(encoding="utf-8"))["classes"]
    config = {"study": "RECONSTRUCTED simulation; not the lost original and not measured webcam accuracy",
              "seeds": args.seeds, "sentences_per_seed": args.sentences, "noise_sigmas": args.noise,
              "words_per_sentence": [3, 5], "frames_per_sign": [36, 54], "window_frames": 40,
              "pause_gap_frames": [12, 18], "continuous_transition_frames": [4, 8],
              "boundary_rest_frames": 40, "adjacent_repeated_labels": False,
              "ar1_rho": .9, "systematic_confusion_probability": 1/7, "label_smoothing": .1,
              "clean_p": .9 + .1/len(classes), "classes": classes,
              "window_target": "largest word share >= .6 in causal 40-frame window; otherwise REST",
              "scored_frames": "all frames, including REST boundaries; not raw current-frame sign accuracy",
              "base_distribution": ".9 * true window class fractions + .1/K; transition windows map to REST",
              "confusions": "per sentence, each word has independent probability 1/7 of a fixed wrong-class swap",
              "visibility": "false during pause gaps and boundary REST; true during continuous transitions",
              "ar1_stationary_std": 1, "baseline_handling": "all methods respect hands-down frames",
              "aggregation": "WER from pooled edit counts within seed; mean and sample SD across seeds",
              "decoder_source_sha256": sha256(ROOT / "asl" / "word_data.py"),
              "metric_source_sha256": sha256(ROOT / "asl" / "evaluation.py"),
              "decoder_config_sha256": sha256(ROOT / "asl" / "words_config.py"),
              "class_metadata_sha256": sha256(args.model_dir / "meta.json"),
              "release_parameters": {"ema_alpha": wc.EMA_ALPHA, "commit_threshold": wc.COMMIT_THRESHOLD,
                  "commit_frames": wc.COMMIT_FRAMES, "segment_threshold": SentenceDecoder.SEGMENT_THRESHOLD,
                  "minimum_segment_frames": SentenceDecoder.MIN_SEGMENT_FRAMES},
              "study_source_sha256": sha256(__file__), "python": platform.python_version(),
              "numpy": np.__version__, "joblib": version("joblib"), "matplotlib": version("matplotlib"),
              "created_utc": datetime.now(timezone.utc).isoformat()}
    atomic_json(args.out / "config.json", config)
    rows, cache = [], {}
    for scenario in ("pauses", "continuous"):
        for seed in args.seeds:
            streams = [sentence_stream(classes, seed, index, scenario, config) for index in range(args.sentences)]
            cache[(scenario, seed)] = streams
            for sigma in args.noise:
                measured = evaluate(streams, classes, sigma)
                rows.extend([{"scenario": scenario, "seed": seed, **row} for row in measured])
                print(f"{scenario:10} seed={seed} noise={sigma:g} "
                      f"window_acc={measured[0]['window_accuracy']:.3f} release_WER={measured[-1]['wer']:.3f}", flush=True)
    write_csv(args.out / "per_seed_results.csv", rows)
    summary = summarize(rows, ["scenario", "method", "noise_sigma"])
    write_csv(args.out / "summary.csv", summary)
    sensitivity = []
    chosen_sigmas = {}
    for scenario, sweep, thresholds in (("pauses", "segment", [.25, .35, .45, .55, .65]),
                                         ("continuous", "commit", [.65, .7, .75, .8, .85, .9, .95])):
        candidates = [row for row in summary if row["scenario"] == scenario and row["method"] == "release"]
        sigma = min(candidates, key=lambda row: abs(row["window_accuracy_mean"]-.6))["noise_sigma"]
        chosen_sigmas[scenario] = sigma
        for seed in args.seeds:
            for threshold in thresholds:
                measured = evaluate(cache[(scenario, seed)], classes, sigma,
                                    segment=threshold if sweep == "segment" else .45,
                                    commit=threshold if sweep == "commit" else .85, methods=("release",))[0]
                sensitivity.append({"scenario": scenario, "seed": seed, "sweep": sweep,
                                    "threshold": threshold, **measured})
        print(f"Completed {sweep} threshold sweep at noise {sigma:g}", flush=True)
    write_csv(args.out / "thresholds_per_seed.csv", sensitivity)
    sensitivity_summary = summarize(sensitivity, ["scenario", "sweep", "threshold", "noise_sigma"])
    write_csv(args.out / "thresholds_summary.csv", sensitivity_summary)
    # Temperature scaling changes confidence while preserving instantaneous argmax.
    p = config["clean_p"]
    temperature = math.log(p*(len(classes)-1)/(1-p)) / math.log(.99*(len(classes)-1)/.01)
    calibration = []
    for scenario in ("pauses", "continuous"):
        sigma = chosen_sigmas[scenario]
        for seed in args.seeds:
            streams = cache[(scenario, seed)]
            original = next(row for row in rows if row["scenario"] == scenario and row["seed"] == seed
                            and row["noise_sigma"] == sigma and row["method"] == "release")
            measured = evaluate(streams, classes, sigma, temperature=temperature, methods=("release",))[0]
            assert measured["window_accuracy"] == original["window_accuracy"]
            calibration.append({"scenario": scenario, "seed": seed, "clean_p": .99, **measured})
    write_csv(args.out / "calibration_per_seed.csv", calibration)
    calibration_summary = summarize(calibration, ["scenario", "method", "noise_sigma", "temperature"])
    write_csv(args.out / "calibration_summary.csv", calibration_summary)
    plot_results(args.out, summary, sensitivity_summary)
    table = [row for row in sensitivity_summary if row["sweep"] == "segment"]
    tex = [r"\begin{tabular}{rrrrrr}", r"Threshold & S & D & I & WER & SD \\", r"\hline"]
    for row in table:
        tex.append(f"{row['threshold']:.2f} & {row['substitutions_per100_mean']:.1f} & "
                   f"{row['deletions_per100_mean']:.1f} & {row['insertions_per100_mean']:.1f} & "
                   f"{100*row['wer_mean']:.1f} & {100*row['wer_std']:.1f} \\\\")
    tex.append(r"\end{tabular}")
    (args.out / "table5_rebuilt.tex").write_text("\n".join(tex)+"\n", encoding="utf-8")
    atomic_json(args.out / "results.json", {"main": summary, "thresholds": sensitivity_summary,
                                            "temperature_ablation": calibration_summary})
    from paper_updates import write_updates
    write_updates(args.out, config, summary, sensitivity_summary, calibration_summary)
    print(f"Completed genuine synthetic experiment. Results saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
