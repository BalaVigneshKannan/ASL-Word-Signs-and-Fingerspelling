"""Reproducible metrics and validation; no training or camera access."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models" / "words_classroom_21"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_hashes(directory=DEFAULT_MODEL):
    return {name: sha256(Path(directory) / name) for name in ("meta.json", "tcn.pt")}


def inference_hashes():
    return {name: sha256(ROOT / "asl" / name) for name in
            ("word_data.py", "word_features.py", "features.py", "words_config.py", "models.py")}


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def canonical_signer(value):
    return "_".join(str(value).strip().casefold().split())


def edit_counts(reference, hypothesis):
    """Unit-cost Levenshtein alignment; deterministic S-before-D-before-I ties."""
    previous = [(j, 0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, truth in enumerate(reference, 1):
        current = [(i, 0, i, 0)]
        for j, guessed in enumerate(hypothesis, 1):
            if truth == guessed:
                current.append(previous[j - 1])
                continue
            cost, substitutions, deletions, insertions = previous[j - 1]
            sub = (cost + 1, substitutions + 1, deletions, insertions)
            cost, substitutions, deletions, insertions = previous[j]
            delete = (cost + 1, substitutions, deletions + 1, insertions)
            cost, substitutions, deletions, insertions = current[j - 1]
            insert = (cost + 1, substitutions, deletions, insertions + 1)
            current.append(min((sub, delete, insert), key=lambda item: item[0]))
        previous = current
    errors, sub, delete, insert = previous[-1]
    return {"substitutions": sub, "deletions": delete, "insertions": insert,
            "reference_words": len(reference), "hypothesis_words": len(hypothesis),
            "errors": errors, "wer": errors / len(reference) if reference else None}


def wilson(correct, total, z=1.959963984540054):
    if total < 1:
        return None
    p = correct / total
    scale = 1 + z*z/total
    centre = (p + z*z/(2*total)) / scale
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / scale
    return [max(0.0, centre-half), min(1.0, centre+half)]


def read_recording(path, classes, allow_synthetic=False):
    """Accept the collector's schema. Bad clips fail validation, never disappear."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as data:
        required = ("right", "left", "pose", "right_ok", "left_ok", "pose_ok",
                    "label", "signer", "width", "height", "left_handed")
        missing = set(required) - set(data.files)
        if missing:
            raise ValueError(f"{path}: missing {sorted(missing)}")
        record = {key: data[key].copy() for key in required}
        if "timestamps_ms" in data.files:
            record["timestamps_ms"] = data["timestamps_ms"].copy()
        record["synthetic"] = bool(data["synthetic"].item()) if "synthetic" in data.files else False
    if record["synthetic"] and not allow_synthetic:
        raise ValueError(f"{path}: synthetic fixtures are not human test recordings")
    for key in ("label", "signer", "width", "height", "left_handed"):
        if np.asarray(record[key]).ndim != 0:
            raise ValueError(f"{path}: {key} must be a scalar")
        record[key] = np.asarray(record[key]).item()
    record["label"] = str(record["label"])
    record["signer"] = str(record["signer"])
    if record["label"] not in classes or record["label"] in ("REST", "FINGERSPELL"):
        raise ValueError(f"{path}: unsupported test word {record['label']!r}")
    if path.parent.name != record["label"]:
        raise ValueError(f"{path}: parent folder must match stored label {record['label']}")
    if not canonical_signer(record["signer"]):
        raise ValueError(f"{path}: signer is empty")
    t = len(record["right"])
    expected = {"right": (t, 21, 3), "left": (t, 21, 3), "pose": (t, 33, 4),
                "right_ok": (t,), "left_ok": (t,), "pose_ok": (t,)}
    if t < 1 or record["width"] <= 0 or record["height"] <= 0:
        raise ValueError(f"{path}: empty clip or invalid image dimensions")
    for key, shape in expected.items():
        value = record[key]
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"{path}: invalid {key} shape or nonfinite values")
        if key.endswith("_ok") and not np.isin(value, [0, 1]).all():
            raise ValueError(f"{path}: {key} must contain booleans")
        if key.endswith("_ok"):
            record[key] = value.astype(bool)
    if "timestamps_ms" in record:
        timestamps = record["timestamps_ms"]
        if timestamps.shape != (t,) or not np.isfinite(timestamps).all() or (np.diff(timestamps) < 0).any():
            raise ValueError(f"{path}: invalid timestamps")
    record["path"] = path
    record["sha256"] = sha256(path)
    return record


def audit_records(records, meta, training_root=None, allow_seen=False):
    hashes = [record["sha256"] for record in records]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Identical test files found. Copied files are not independent trials.")
    trained_signers = {canonical_signer(s) for s in meta.get("signers", [])}
    test_signers = {canonical_signer(r["signer"]) for r in records}
    overlap = sorted(trained_signers & test_signers)
    if overlap and not allow_seen:
        raise ValueError(f"Training/test signer IDs overlap: {overlap}. Use a genuinely new signer, "
                         "or label a seen-signer evaluation explicitly with --allow-seen-signers.")
    training_files = sorted(Path(training_root).rglob("*.npz")) if training_root else []
    training_hashes = {sha256(p) for p in training_files}
    if training_hashes & set(hashes):
        raise ValueError("A test file is byte-identical to a training file.")
    return {"test_signer_ids": sorted(test_signers), "overlapping_signer_ids": overlap,
            "signer_id_check": "overlap" if overlap else "disjoint IDs",
            "physical_signer_independence": "must be confirmed by the team; IDs cannot prove identity",
            "training_files_checked": len(training_files),
            "historical_training_clip_overlap": "file-hash check only" if training_files else
                "not independently verifiable: historical training clips are unavailable"}


def replay_recording(record, recognizer):
    """Recorded-landmark replay with the release recognizer and sentence decoder.

    End-of-clip flush matches an explicit segment boundary (Enter), not an
    evaluation of unknown boundaries in continuous live signing.
    """
    from .body_tracker import BodyResult
    from .word_data import SentenceDecoder

    recognizer.reset()
    recognizer.left_handed = bool(record["left_handed"])
    decoder = SentenceDecoder(recognizer.classes)
    emitted = []
    timestamps = record.get("timestamps_ms", np.arange(len(record["right"])) * (1000/30))
    for i, timestamp in enumerate(timestamps):
        hands = {}
        if record["right_ok"][i]:
            hands["Right"] = record["right"][i]
        if record["left_ok"][i]:
            hands["Left"] = record["left"][i]
        pose = record["pose"][i] if record["pose_ok"][i] else None
        result = BodyResult(hands=hands, pose=pose, width=int(record["width"]), height=int(record["height"]))
        probabilities, _, _ = recognizer.push(result)
        word = decoder.update(probabilities, recognizer.hands_recent(), float(timestamp)/1000)
        if word and word != ".":
            emitted.append(word)
    word = decoder.update(None, False, float(timestamps[-1])/1000 + 1/30)
    if word and word != ".":
        emitted.append(word)
    return emitted
