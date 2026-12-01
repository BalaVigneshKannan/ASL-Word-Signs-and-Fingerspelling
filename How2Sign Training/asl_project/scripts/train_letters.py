"""
Train and compare SVM, Random Forest and MLP on your recorded letters.

    python scripts/train_letters.py

Writes:
    models/letters_best.joblib          best model (used by live_demo.py)
    models/letters_<svm|rf|mlp>.joblib  every model
    reports/letters_cm_<model>.png      confusion matrix images
    reports/letters_results.txt         accuracy + per-letter report
"""
import argparse
import glob
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import CalibratedClassifierCV  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.features import letter_features  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def augment(clip, rng):
    """Small random rotation, scale, shift and jitter of a (T,21,2) hand clip."""
    c = clip - clip[:, :1].mean(0, keepdims=True)
    th = rng.uniform(-0.25, 0.25)                                  # about +-15 degrees
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    c = c @ R.T * rng.uniform(0.85, 1.15)
    c += rng.normal(0, 0.01 * np.abs(c).max(), c.shape)
    return c + clip[:, :1].mean(0, keepdims=True)


def load(data_dir, n_aug, seed=0):
    rng = np.random.default_rng(seed)
    files = sorted(glob.glob(os.path.join(data_dir, "*", "*.npz")))
    if not files:
        sys.exit(f"No samples in {data_dir}. Record some first: python scripts/collect.py letters")
    X, y, groups = [], [], []
    for gi, f in enumerate(files):
        d = np.load(f)
        clip, mirror, lab = d["hand"], bool(d["is_left"]), os.path.basename(os.path.dirname(f))
        for k in range(n_aug + 1):
            c = clip if k == 0 else augment(clip, rng)
            X.append(letter_features(c, mirror))
            y.append(lab)
            groups.append(gi)
    return np.array(X), np.array(y), np.array(groups)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "letters"))
    ap.add_argument("--aug", type=int, default=4, help="augmented copies per recorded sample (train only)")
    ap.add_argument("--test-size", type=float, default=0.2)
    a = ap.parse_args()

    X, y, g = load(a.data, a.aug)
    # Split by ORIGINAL recording so augmented copies never leak into the test set
    uniq = np.unique(g)
    lab_of = {gi: y[g == gi][0] for gi in uniq}
    tr_g, te_g = train_test_split(uniq, test_size=a.test_size, random_state=0,
                                  stratify=[lab_of[i] for i in uniq])
    tr = np.isin(g, tr_g)
    te = np.isin(g, te_g) & (np.arange(len(g)) == np.searchsorted(g, g))   # originals only in test
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    labels = sorted(set(y))
    print(f"{len(labels)} letters, {len(uniq)} recordings -> train {len(Xtr)} (with aug), test {len(Xte)}")

    models = {
        # Calibrated SVM gives probabilities (SVC(probability=True) is deprecated in new scikit-learn)
        "svm": make_pipeline(StandardScaler(), CalibratedClassifierCV(SVC(C=10, gamma="scale"), cv=3, ensemble=False)),
        "rf": RandomForestClassifier(n_estimators=400, random_state=0, n_jobs=-1),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier((256, 128), alpha=1e-3, max_iter=600,
                                                             early_stopping=True, random_state=0)),
    }
    os.makedirs(os.path.join(ROOT, "models"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    report, best = [], (None, -1)
    for name, m in models.items():
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        acc = accuracy_score(yte, pred)
        print(f"{name.upper():4s} test accuracy: {acc:.3f}")
        report.append(f"===== {name.upper()}  accuracy {acc:.4f}\n"
                      + classification_report(yte, pred, labels=labels, zero_division=0))
        joblib.dump(m, os.path.join(ROOT, "models", f"letters_{name}.joblib"))
        fig, ax = plt.subplots(figsize=(11, 10))
        ConfusionMatrixDisplay.from_predictions(yte, pred, labels=labels, ax=ax, colorbar=False,
                                                cmap="Blues", xticks_rotation=0)
        ax.set_title(f"Letters - {name.upper()} (accuracy {acc:.1%})")
        fig.tight_layout()
        fig.savefig(os.path.join(ROOT, "reports", f"letters_cm_{name}.png"), dpi=120)
        plt.close(fig)
        if acc > best[1]:
            best = (name, acc)

    joblib.dump(models[best[0]], os.path.join(ROOT, "models", "letters_best.joblib"))
    with open(os.path.join(ROOT, "reports", "letters_results.txt"), "w") as fh:
        fh.write(f"Best model: {best[0].upper()} ({best[1]:.4f})\n\n" + "\n".join(report))
    print(f"Best: {best[0].upper()} ({best[1]:.3f}) -> models/letters_best.joblib")


if __name__ == "__main__":
    main()
