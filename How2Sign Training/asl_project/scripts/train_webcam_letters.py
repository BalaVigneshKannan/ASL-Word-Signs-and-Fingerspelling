"""Train a webcam letter model from local recordings and the ASLNow landmark pack."""

from pathlib import Path
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from train_letters import ROOT, augment, letter_features

root = Path(ROOT)
rng = np.random.default_rng(0)


def local_examples():
    clips, labels, left = [], [], []
    for path in sorted((root / "data" / "letters").glob("*/*.npz")):
        with np.load(path, allow_pickle=False) as data:
            clips.append(data["hand"])
            left.append(bool(data["is_left"]))
        labels.append(path.parent.name)
    return list(zip(clips, labels, left))


def public_examples(path):
    with np.load(path, allow_pickle=False) as data:
        labels = data["labels"]
        points = data["landmarks"][..., :2]
    train, test = [], []
    for label in sorted(set(labels)):
        if label in ("J", "Z"):
            continue  # Use captured motion for these two letters.
        indices = np.flatnonzero(labels == label)
        group_size = 1 if label == "REST" else 4
        if len(indices) % group_size:
            raise ValueError(f"Unexpected ASLNow pack layout for {label}")
        groups = indices.reshape(-1, group_size)
        tr, te = train_test_split(groups, test_size=0.2, random_state=0)
        train.extend((points[i], label, False) for i in tr.ravel())
        test.extend((points[i], label, False) for i in te.ravel())
    return train, test


def features(examples, extra=0):
    x, y = [], []
    for clip, label, left in examples:
        x.append(letter_features(clip, mirror=left))
        y.append(label)
        for index in range(extra):
            x.append(letter_features(augment(clip, rng), mirror=left ^ (index % 2 == 0)))
            y.append(label)
    return np.array(x), np.array(y)


def metrics(model, data):
    x, y = data
    p = model.predict_proba(x)
    labels, confidence = model.classes_[p.argmax(axis=1)], p.max(axis=1)
    return {
        "total": len(y),
        "correct": int((labels == y).sum()),
        "accepted_correct": int(((labels == y) & (confidence >= .55)).sum()),
        "accepted_wrong": int(((labels != y) & (confidence >= .55) & (labels != "REST")).sum()),
    }


def main():
    local = local_examples()
    local_train, local_test = train_test_split(
        local, test_size=.2, stratify=[label for _, label, _ in local], random_state=0)
    public_train, public_test = public_examples(Path(sys.argv[1]))
    local_x, local_y = features(local_train, extra=12)
    public_x, public_y = features(public_train)
    x, y = np.concatenate([local_x, public_x]), np.concatenate([local_y, public_y])
    tests = {
        "local": features(local_test),
        "public_static": features([(c, l, h) for c, l, h in public_test if l != "REST"]),
        "public_rest": features([(c, l, h) for c, l, h in public_test if l == "REST"]),
    }
    baseline = joblib.load(root / "models" / "letters_best.joblib")
    candidates = {
        "baseline": baseline,
        "rf": RandomForestClassifier(n_estimators=220, random_state=0, n_jobs=4),
        "mlp": make_pipeline(StandardScaler(), MLPClassifier(
            (128, 64), early_stopping=True, max_iter=140, random_state=0)),
    }
    print(f"Training rows: {len(x)}. Local originals: {len(local_train)}.", flush=True)
    best = None
    for name, model in candidates.items():
        if name != "baseline":
            model.fit(x, y)
        results = {key: metrics(model, test) for key, test in tests.items()}
        print(name, results, flush=True)
        if name == "baseline":
            continue
        score = sum((r["accepted_correct"] - r["accepted_wrong"]) / r["total"]
                    for r in results.values())
        if best is None or score > best[0]:
            best = score, name, model
    print("Selected:", best[1], flush=True)
    joblib.dump(best[2], root / "models" / "letters_robust.joblib", compress=3)


if __name__ == "__main__":
    main()
