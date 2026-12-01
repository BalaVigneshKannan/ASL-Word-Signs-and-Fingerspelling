"""Train and evaluate the recognisers on the recorded data.

    python train.py                      # all models, signer-disjoint evaluation, then final models
    python train.py --models svm,tcn     # only some models
    python train.py --ablate             # also compare normalisation modes (full / rotate / none)
    python train.py --quick              # fewer TCN epochs, for a fast check

Evaluation follows the report:
  * signer-disjoint: leave-one-signer-out (LOSO) when 2+ signers are recorded,
    so every test letter comes from a person the model never saw;
  * a random clip-level split (same signers in train and test) as the "seen" control,
    so the signer gap = F1(seen) - F1(unseen) can be reported;
  * accuracy, macro-F1 with a clip-level bootstrap 95% CI, per-letter F1,
    confusion matrix, parameter count, file size and CPU inference time.
Final models are then trained on all data and saved to models/ for the demo.
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from asl import config
from asl.data import clip_windows, load_clips
from asl.features import window_vector
from asl.models import ALL_MODELS, TCNClassifier, make_static, n_params_static


warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
try:
    from sklearn.exceptions import UndefinedMetricWarning
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
except ImportError:
    pass


def featurize(clips, mode, aug_copies, seed):
    """Windows for every clip; augmented copies are flagged so they are never tested on."""
    rng = np.random.default_rng(seed)
    seqs, y, clip_id, is_aug = [], [], [], []
    for k, c in enumerate(clips):
        for rep in range(1 + aug_copies):
            for s in clip_windows(c, mode, rng=rng, augment=rep > 0):
                seqs.append(s); y.append(c.label); clip_id.append(k); is_aug.append(rep > 0)
    X_seq = np.stack(seqs).astype(np.float32)
    X_win = np.stack([window_vector(s) for s in seqs]).astype(np.float32)
    return X_seq, X_win, np.array(y), np.array(clip_id), np.array(is_aug)


def fit_predict(name, Xs_tr, Xw_tr, y_tr, Xs_te, Xw_te, n_classes, epochs, val=None, verbose=False):
    if name == "tcn":
        m = TCNClassifier(epochs=epochs)
        if val is not None:
            m.fit(Xs_tr, y_tr, val[0], val[1], n_classes=n_classes, verbose=verbose)
        else:
            m.fit(Xs_tr, y_tr, n_classes=n_classes, verbose=verbose)
        return m, m.predict_proba(Xs_te)
    m = make_static(name)
    m.fit(Xw_tr, y_tr)
    proba = np.zeros((len(Xw_te), n_classes), np.float32)
    proba[:, m.classes_] = m.predict_proba(Xw_te)
    return m, proba


def bootstrap_f1(y, p, groups, n=500, seed=0):
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx_by = {g: np.where(groups == g)[0] for g in ug}
    vals = []
    for _ in range(n):
        pick = rng.choice(ug, len(ug), replace=True)
        idx = np.concatenate([idx_by[g] for g in pick])
        vals.append(f1_score(y[idx], p[idx], average="macro", labels=np.unique(y[idx]), zero_division=0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=",".join(ALL_MODELS), help="comma list from svm,rf,mlp,tcn")
    ap.add_argument("--norm", default="full", choices=["full", "rotate", "none"], help="normalisation for the final models")
    ap.add_argument("--ablate", action="store_true", help="also evaluate all normalisation modes")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--aug", type=int, default=2, help="augmented copies per training clip")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data", default=str(config.DATA_DIR))
    ap.add_argument("--no-eval", action="store_true", help="skip evaluation, just train final models")
    ap.add_argument("--report-only", action="store_true",
                    help="rebuild results/report.md from the saved results (no training)")
    args = ap.parse_args()
    if args.report_only:
        return rebuild_report(Path(args.data))
    if args.quick:
        args.epochs, args.aug = 6, 1
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    clips = load_clips(Path(args.data))
    if not clips:
        raise SystemExit(f"No clips in {args.data}. Record data with: python collect.py")
    labels_present = [c for c in config.CLASSES if any(cl.label == c for cl in clips)]
    classes = labels_present
    cidx = {c: i for i, c in enumerate(classes)}
    signers = sorted({c.signer for c in clips})
    print(f"{len(clips)} clips from {len(signers)} data source(s); {len(classes)} classes")
    missing = [c for c in config.CLASSES if c not in classes]
    if missing:
        print(f"Note: no data yet for {', '.join(missing)} (they will not be recognised)")

    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.MODEL_DIR.mkdir(exist_ok=True)
    clip_signer = np.array([c.signer for c in clips])
    rows, report = [], {}
    modes = ["full", "rotate", "none"] if args.ablate else [args.norm]

    if not args.no_eval:
        for mode in modes:
            t0 = time.time()
            X_seq, X_win, y_lab, clip_id, is_aug = featurize(clips, mode, args.aug, config.SEED)
            y = np.array([cidx[l] for l in y_lab])
            w_signer = clip_signer[clip_id]
            print(f"\n[{mode}] {int((~is_aug).sum())} windows (+{int(is_aug.sum())} augmented), features in {time.time() - t0:.1f}s")

            # ---- split definitions
            splits = []
            if len(signers) >= 2:
                for k, s in enumerate(signers, 1):
                    splits.append(("unseen", f"person {k}", w_signer != s, (w_signer == s) & ~is_aug))
            else:
                print("Only one data source: the unseen-person test needs recordings from 2+ people. Reporting the seen split only.")
            rng = np.random.default_rng(config.SEED)
            test_clips = set()
            for lab in classes:                       # 20% of each letter's clips, all signers
                ks = [k for k, c in enumerate(clips) if c.label == lab]
                rng.shuffle(ks)
                test_clips.update(ks[: max(1, len(ks) // 5)] if len(ks) > 1 else [])
            te_mask = np.isin(clip_id, list(test_clips))
            splits.append(("seen", "random20", ~te_mask, te_mask & ~is_aug))

            for name in models:
                for kind in ("unseen", "seen"):
                    parts = [s for s in splits if s[0] == kind]
                    if not parts:
                        continue
                    ys, ps, gs = [], [], []
                    for _, fold, tr, te in parts:
                        val = None
                        if name == "tcn" and kind == "unseen":
                            tr_signers = sorted(set(w_signer[tr]))
                            if len(tr_signers) >= 3:
                                vs = tr_signers[-1]
                                vmask = tr & (w_signer == vs) & ~is_aug
                                tr = tr & (w_signer != vs)
                                val = (X_seq[vmask], y[vmask])
                        m, proba = fit_predict(name, X_seq[tr], X_win[tr], y[tr], X_seq[te], X_win[te],
                                               len(classes), args.epochs, val)
                        ys.append(y[te]); ps.append(proba.argmax(1)); gs.append(clip_id[te])
                        f1 = f1_score(y[te], proba.argmax(1), average="macro", labels=np.unique(y[te]))
                        print(f"  {name:4s} {kind:6s} fold {fold:10s} macro-F1 {f1:.3f}")
                    yy, pp, gg = np.concatenate(ys), np.concatenate(ps), np.concatenate(gs)
                    f1 = f1_score(yy, pp, average="macro", labels=np.unique(yy))
                    lo, hi = bootstrap_f1(yy, pp, gg)
                    acc = accuracy_score(yy, pp)
                    rows.append(dict(model=name, norm=mode, split=kind, folds=len(parts),
                                     accuracy=round(acc, 4), macro_f1=round(f1, 4),
                                     ci_low=round(lo, 4), ci_high=round(hi, 4), n_test=int(len(yy))))
                    if mode == args.norm:
                        report[(name, kind)] = (yy, pp)
                    print(f"  => {name} {kind}: acc {acc:.3f}  macro-F1 {f1:.3f} [{lo:.3f}, {hi:.3f}]")

        # ---- save evaluation tables and plots
        import csv
        with open(config.RESULTS_DIR / "results.csv", "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader(); wr.writerows(rows)
        per_letter = {}
        for (name, kind), (yy, pp) in report.items():
            f1s = f1_score(yy, pp, average=None, labels=range(len(classes)), zero_division=0)
            per_letter[f"{name}_{kind}"] = {c: round(float(v), 3) for c, v in zip(classes, f1s)}
            plot_confusion(confusion_matrix(yy, pp, labels=range(len(classes))), classes,
                           config.RESULTS_DIR / f"confusion_{name}_{kind}.png", f"{name.upper()} ({kind} signers)")
        (config.RESULTS_DIR / "per_letter_f1.json").write_text(json.dumps(per_letter, indent=1), encoding="utf-8")

    # ---- final models on all data, for the demo
    print(f"\nTraining final models on all data (norm={args.norm}) ...")
    X_seq, X_win, y_lab, clip_id, is_aug = featurize(clips, args.norm, args.aug, config.SEED)
    y = np.array([cidx[l] for l in y_lab])
    sizes = []
    for name in models:
        m, _ = fit_predict(name, X_seq, X_win, y, X_seq[:1], X_win[:1], len(classes), args.epochs, verbose=False)
        path = config.MODEL_DIR / ("tcn.pt" if name == "tcn" else f"{name}.joblib")
        if name == "tcn":
            m.save(path); params = m.n_params()
        else:
            if name == "rf":
                m.set_params(n_jobs=1)        # one window at a time: parallel threads only add overhead
            joblib.dump(m, path); params = n_params_static(m)
        # CPU latency for one window (batch 1), after warm-up
        xs, xw = X_seq[:1], X_win[:1]
        for _ in range(10):
            m.predict_proba(xs if name == "tcn" else xw)
        ts = []
        for i in range(200):
            j = i % len(X_seq)
            t = time.perf_counter()
            m.predict_proba(X_seq[j:j + 1] if name == "tcn" else X_win[j:j + 1])
            ts.append((time.perf_counter() - t) * 1000)
        sizes.append(dict(model=name, params=params, file_kb=round(path.stat().st_size / 1024, 1),
                          infer_ms_p50=round(float(np.median(ts)), 3),
                          infer_ms_p95=round(float(np.percentile(ts, 95)), 3)))
        print(f"  saved {path.name}: {params} params, {sizes[-1]['file_kb']} KB, "
              f"{sizes[-1]['infer_ms_p50']} ms/window (p50)")
    meta = dict(classes=classes, norm_mode=args.norm, window=config.WINDOW, signers=signers,
                models=models, trained=time.strftime("%Y-%m-%d %H:%M"))
    (config.MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (config.RESULTS_DIR / "model_size_latency.json").write_text(json.dumps(sizes, indent=1), encoding="utf-8")
    write_markdown(rows, sizes, signers, classes, len(clips))
    print(f"\nReport: {config.RESULTS_DIR / 'report.md'}")


def plot_confusion(cm, classes, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(classes, fontsize=7, rotation=90)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(classes, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cmn[i, j] >= 0.1:
                ax.text(j, i, f"{cmn[i, j]:.1f}".lstrip("0"), ha="center", va="center", fontsize=5,
                        color="white" if cmn[i, j] > 0.5 else "black")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def rebuild_report(data_dir):
    """Write report.md again from results.csv + model_size_latency.json (after a crash)."""
    import csv
    res, sz, meta = (config.RESULTS_DIR / "results.csv", config.RESULTS_DIR / "model_size_latency.json",
                     config.MODEL_DIR / "meta.json")
    if not sz.exists() or not meta.exists():
        raise SystemExit("No saved results found. Run: python train.py")
    rows = []
    if res.exists():
        with open(res, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                for k in ("accuracy", "macro_f1", "ci_low", "ci_high"):
                    r[k] = float(r[k])
                rows.append(r)
    sizes = json.loads(sz.read_text(encoding="utf-8"))
    m = json.loads(meta.read_text(encoding="utf-8"))
    write_markdown(rows, sizes, m.get("signers", []), m.get("classes", []), len(load_clips(data_dir)))
    print(f"Report: {config.RESULTS_DIR / 'report.md'}")


def write_markdown(rows, sizes, signers, classes, n_clips):
    L = ["# ASL fingerspelling: evaluation report", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')}. {n_clips} clips from {len(signers)} data sources, "
         f"{len(classes)} classes.", "",
         "**unseen** = leave-one-signer-out (test signer never seen in training). "
         "**seen** = random 20% of clips, same signers in train and test.", ""]
    if rows:
        L += ["## Recognition", "", "| Model | Norm | Split | Accuracy | Macro-F1 | 95% CI | Test windows |",
              "|---|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['model']} | {r['norm']} | {r['split']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
                     f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {r['n_test']} |")
        gaps = {}
        for r in rows:
            gaps.setdefault((r["model"], r["norm"]), {})[r["split"]] = r["macro_f1"]
        g = [(k, v["seen"] - v["unseen"]) for k, v in gaps.items() if "seen" in v and "unseen" in v]
        if g:
            L += ["", "## Signer gap (macro-F1 seen − unseen)", "", "| Model | Norm | Gap |", "|---|---|---|"]
            L += [f"| {m} | {n} | {d:+.3f} |" for (m, n), d in g]
    L += ["", "## Model size and CPU inference (one window, batch 1)", "",
          "| Model | Parameters | File (KB) | p50 ms | p95 ms |", "|---|---|---|---|---|"]
    L += [f"| {s['model']} | {s['params']:,} | {s['file_kb']} | {s['infer_ms_p50']} | {s['infer_ms_p95']} |" for s in sizes]
    L += ["", "Confusion matrices: `confusion_<model>_<split>.png`. Per-letter F1: `per_letter_f1.json`.",
          "End-to-end camera-to-text latency: run `demo.py`, then `benchmark.py`."]
    (config.RESULTS_DIR / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
