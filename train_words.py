"""Train and evaluate the word-sign recognisers (data recorded with collect_words.py).

    python train_words.py                 # SVM, MLP and TCN, signer-disjoint evaluation, final models
    python train_words.py --models tcn    # only the TCN
    python train_words.py --quick         # fast check

Same protocol as train.py: leave-one-signer-out (unseen signers) when 2+ signers
exist, a random 20% clip split (seen signers) as control, macro-F1 with a
clip-level bootstrap CI, confusion matrices, model size and CPU time.
Writes results/words_report.md and models/words/.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from asl import config
from asl import words_config as wc
from asl.models import TCNClassifier, n_params_static
from asl.word_data import clip_frame_vectors, clip_windows, load_word_clips
from asl.word_features import window_sequence, window_vector
from train import bootstrap_f1, fit_predict, plot_confusion  # shared helpers (also sets warning filters)


def transition_windows(clips, rng, per_clip=1):
    """REST examples for the moments *between* signs: the end of one clip joined to the
    start of another clip of the same signer, cut so that neither sign is complete.
    Without these, a window that straddles two signs can look like a third sign."""
    if wc.REST not in {c.label for c in clips}:
        return []
    cache = {}
    def fv(k):
        if k not in cache:
            c = clips[k]
            cache[k] = clip_frame_vectors(c.right, c.left, c.pose, c.r_ok, c.l_ok, c.p_ok,
                                          c.width, c.height, c.left_handed)
        return cache[k]
    by_signer = {}
    for k, c in enumerate(clips):
        if c.label not in wc.NON_WORDS:
            by_signer.setdefault(c.signer, []).append(k)
    out = []
    W = wc.WINDOW
    for signer, ks in by_signer.items():
        if len(ks) < 2:
            continue
        for _ in range(per_clip * len(ks)):
            a, b = rng.choice(ks, 2, replace=False)
            if clips[a].label == clips[b].label:
                continue
            fa, ta = fv(a); fb, tb = fv(b)
            cut = int(rng.integers(int(W * 0.35), int(W * 0.65)))
            frames = fa[-cut:] + fb[:W - cut]
            tracks = ta[-cut:] + tb[:W - cut]
            if len(frames) == W:
                out.append((window_sequence(frames, tracks), a))
    return out


def featurize(clips, aug, seed):
    rng = np.random.default_rng(seed)
    seqs, y, cid, is_aug = [], [], [], []
    for k, c in enumerate(clips):
        for rep in range(1 + aug):
            for s in clip_windows(c, rng=rng, augment=rep > 0):
                seqs.append(s); y.append(c.label); cid.append(k); is_aug.append(rep > 0)
    for s, k in transition_windows(clips, rng):
        seqs.append(s); y.append(wc.REST); cid.append(k); is_aug.append(True)   # training only
    if not seqs:
        raise SystemExit("No usable windows. Record with collect_words.py first.")
    Xs = np.stack(seqs)
    Xw = np.stack([window_vector(s) for s in seqs])
    return Xs, Xw, np.array(y), np.array(cid), np.array(is_aug)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="svm,mlp,tcn")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--aug", type=int, default=3)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--no-eval", action="store_true")
    ap.add_argument("--data", default=str(wc.WORD_DATA_DIR))
    ap.add_argument("--words", help="comma-separated subset of word labels to train")
    ap.add_argument("--model-dir", type=Path, default=wc.WORD_MODEL_DIR)
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.aug = 8, 1
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    selected = wc.WORD_CLASSES
    if args.words is not None:
        selected = [word.strip().upper().replace(" ", "-") for word in args.words.split(",")]
        unknown = sorted(set(selected) - set(wc.WORD_CLASSES))
        if unknown:
            ap.error(f"Unknown word labels: {', '.join(unknown)}")
    clips = load_word_clips(Path(args.data), classes=selected)
    if not clips:
        raise SystemExit(f"No clips in {args.data}. Record with: python collect_words.py")
    classes = [c for c in wc.WORD_CLASSES if c in selected and any(cl.label == c for cl in clips)]
    cidx = {c: i for i, c in enumerate(classes)}
    signers = sorted({c.signer for c in clips})
    print(f"{len(clips)} word clips from {len(signers)} data source(s); {len(classes)} classes")
    missing = [c for c in selected if c not in classes]
    if missing and args.words is not None:
        ap.error(f"No training recordings for: {', '.join(missing)}")
    if missing:
        print(f"Note: no data yet for {', '.join(missing)}")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    clip_signer = np.array([c.signer for c in clips])
    rows, report = [], {}

    if not args.no_eval:
        t0 = time.time()
        Xs, Xw, yl, cid, is_aug = featurize(clips, args.aug, config.SEED)
        y = np.array([cidx[l] for l in yl]); ws = clip_signer[cid]
        print(f"{int((~is_aug).sum())} windows (+{int(is_aug.sum())} augmented), features in {time.time() - t0:.1f}s")
        splits = []
        if len(signers) >= 2:
            splits += [("unseen", f"person {k}", ws != s, (ws == s) & ~is_aug) for k, s in enumerate(signers, 1)]
        else:
            print("Only one data source: the unseen-person test needs recordings from 2+ people. Reporting the seen split only.")
        rng = np.random.default_rng(config.SEED); test = set()
        for lab in classes:
            ks = [k for k, c in enumerate(clips) if c.label == lab]; rng.shuffle(ks)
            test.update(ks[: max(1, len(ks) // 5)] if len(ks) > 1 else [])
        te = np.isin(cid, list(test))
        splits.append(("seen", "random20", ~te, te & ~is_aug))
        for name in models:
            for kind in ("unseen", "seen"):
                parts = [s for s in splits if s[0] == kind]
                if not parts:
                    continue
                ys, ps, gs = [], [], []
                for _, fold, tr, tm in parts:
                    _, proba = fit_predict(name, Xs[tr], Xw[tr], y[tr], Xs[tm], Xw[tm], len(classes), args.epochs)
                    ys.append(y[tm]); ps.append(proba.argmax(1)); gs.append(cid[tm])
                    print(f"  {name:4s} {kind:6s} fold {fold:10s} macro-F1 "
                          f"{f1_score(y[tm], proba.argmax(1), average='macro', labels=np.unique(y[tm])):.3f}")
                yy, pp, gg = map(np.concatenate, (ys, ps, gs))
                f1 = f1_score(yy, pp, average="macro", labels=np.unique(yy)); lo, hi = bootstrap_f1(yy, pp, gg)
                rows.append(dict(model=name, split=kind, accuracy=round(accuracy_score(yy, pp), 4),
                                 macro_f1=round(f1, 4), ci_low=round(lo, 4), ci_high=round(hi, 4), n_test=len(yy)))
                report[(name, kind)] = (yy, pp)
                print(f"  => {name} {kind}: acc {rows[-1]['accuracy']:.3f}  macro-F1 {f1:.3f} [{lo:.3f}, {hi:.3f}]")
        for (name, kind), (yy, pp) in report.items():
            plot_confusion(confusion_matrix(yy, pp, labels=range(len(classes))), classes,
                           config.RESULTS_DIR / f"words_confusion_{name}_{kind}.png", f"Words: {name.upper()} ({kind})")

    print("\nTraining final word models on all data ...")
    Xs, Xw, yl, cid, is_aug = featurize(clips, args.aug, config.SEED)
    y = np.array([cidx[l] for l in yl])
    sizes = []
    for name in models:
        m, _ = fit_predict(name, Xs, Xw, y, Xs[:1], Xw[:1], len(classes), args.epochs)
        path = args.model_dir / ("tcn.pt" if name == "tcn" else f"{name}.joblib")
        if name == "tcn":
            m.save(path); params = m.n_params()
        else:
            joblib.dump(m, path); params = n_params_static(m)
        x1 = Xs[:1] if name == "tcn" else Xw[:1]
        for _ in range(10):
            m.predict_proba(x1)
        ts = []
        for _ in range(100):
            t = time.perf_counter(); m.predict_proba(x1); ts.append((time.perf_counter() - t) * 1000)
        sizes.append(dict(model=name, params=params, file_kb=round(path.stat().st_size / 1024, 1),
                          infer_ms_p50=round(float(np.median(ts)), 3), infer_ms_p95=round(float(np.percentile(ts, 95)), 3)))
        print(f"  saved {path.name}: {params} params, {sizes[-1]['file_kb']} KB, {sizes[-1]['infer_ms_p50']} ms/window")
    (args.model_dir / "meta.json").write_text(json.dumps(dict(
        classes=classes, window=wc.WINDOW, signers=signers, models=models,
        trained=time.strftime("%Y-%m-%d %H:%M")), indent=1), encoding="utf-8")

    L = ["# ASL word signs: evaluation report", "",
         f"{len(clips)} clips from {len(signers)} data sources, {len(classes)} classes: {', '.join(classes)}.", "",
         "**unseen** = leave-one-signer-out; **seen** = random 20% of clips (same signers).", ""]
    if rows:
        L += ["| Model | Split | Accuracy | Macro-F1 | 95% CI | Test windows |", "|---|---|---|---|---|---|"]
        L += [f"| {r['model']} | {r['split']} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | "
              f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {r['n_test']} |" for r in rows]
    L += ["", "| Model | Parameters | File (KB) | p50 ms | p95 ms |", "|---|---|---|---|---|"]
    L += [f"| {s['model']} | {s['params']:,} | {s['file_kb']} | {s['infer_ms_p50']} | {s['infer_ms_p95']} |" for s in sizes]
    L += ["", "Sentence-level word error rate: run `demo_words.py --sentence-test`."]
    report_path = (config.RESULTS_DIR / "words_report.md" if args.model_dir == wc.WORD_MODEL_DIR
                   else args.model_dir / "words_report.md")
    report_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\nReport: {report_path}")


if __name__ == "__main__":
    main()
