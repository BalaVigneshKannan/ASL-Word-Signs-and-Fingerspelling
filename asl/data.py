"""Reading recorded clips and turning them into training windows.

A clip is saved by collect.py as data/<signer>/<label>/<signer>_<label>_<n>.npz with
  landmarks  (F, 21, 3) float32, pixels (zeros where no hand)
  valid      (F,) bool, True where MediaPipe found a hand
  handedness (F,) str  ("Left"/"Right"/"")
  label, signer, fps, width, height
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config
from .features import make_windows, sequence_features, window_vector


@dataclass
class Clip:
    path: Path
    signer: str
    label: str
    landmarks: np.ndarray
    valid: np.ndarray
    handedness: list


def load_clips(data_dir: Path = config.DATA_DIR, classes=None) -> list[Clip]:
    classes = classes or config.CLASSES
    clips = []
    for f in sorted(Path(data_dir).glob("*/*/*.npz")):
        z = np.load(f, allow_pickle=False)
        label = str(z["label"])
        if label not in classes:
            continue
        hand = [str(h) for h in z["handedness"]] if "handedness" in z else [""] * len(z["valid"])
        clips.append(Clip(f, str(z["signer"]), label,
                          z["landmarks"].astype(np.float32), z["valid"].astype(bool), hand))
    # packs: many clips in one file (used for downloaded public data): data/<signer>/pack.npz
    for f in sorted(Path(data_dir).glob("*/*pack.npz")):
        z = np.load(f, allow_pickle=False)
        L, V = z["landmarks"].astype(np.float32), z["valid"].astype(bool)
        labels, hands = [str(x) for x in z["labels"]], [str(x) for x in z["handedness"]]
        signers = [str(x) for x in z["signers"]] if "signers" in z else [f.parent.name] * len(labels)
        for i, label in enumerate(labels):
            if label in classes:
                clips.append(Clip(f, signers[i], label, L[i], V[i], [hands[i]] * L.shape[1]))
    return clips


def save_pack(path: Path, landmarks, labels, handedness, signers=None, valid=None):
    """Save many equal-length clips in one file. landmarks: (N, T, 21, 3) pixels."""
    landmarks = np.asarray(landmarks, np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    extra = {"signers": np.array(signers)} if signers is not None else {}
    np.savez_compressed(path, landmarks=landmarks, labels=np.array(labels),
                        handedness=np.array(handedness),
                        valid=np.ones(landmarks.shape[:2], bool) if valid is None else valid, **extra)


def clip_windows(clip: Clip, mode="full", window=config.WINDOW, stride=config.WINDOW_STRIDE,
                 rng=None, augment=False):
    """Yield (sequence_features (T,165)) for every usable window of a clip."""
    from .features import augment_landmarks
    lms, valid = clip.landmarks, clip.valid
    out = []
    for s, e in make_windows(len(lms), window, stride):
        v = valid[s:e]
        if v.sum() < min(config.MIN_VALID_FRAMES, len(v)):
            continue
        l = lms[s:e]
        if augment and rng is not None:
            l, v = augment_landmarks(l, v, rng)
        seq = sequence_features(l, v, clip.handedness[s:e], mode=mode)
        if len(seq) < window:                          # short clip: pad by repeating last frame
            seq = np.concatenate([seq, np.repeat(seq[-1:], window - len(seq), 0)])
        out.append(seq)
    return out


def build_arrays(clips: list[Clip], classes, mode="full", augment_copies=0, seed=config.SEED):
    """Return X_seq (N,T,165), X_win (N,330), y (N,), signer (N,), clip_id (N,)."""
    rng = np.random.default_rng(seed)
    cidx = {c: i for i, c in enumerate(classes)}
    seqs, ys, signers, clip_ids = [], [], [], []
    for k, clip in enumerate(clips):
        for rep in range(1 + augment_copies):
            for seq in clip_windows(clip, mode, rng=rng, augment=rep > 0):
                seqs.append(seq)
                ys.append(cidx[clip.label])
                signers.append(clip.signer)
                clip_ids.append(k)
    if not seqs:
        raise SystemExit("No usable windows found. Record data with collect.py first.")
    X_seq = np.stack(seqs).astype(np.float32)
    X_win = np.stack([window_vector(s) for s in seqs]).astype(np.float32)
    return X_seq, X_win, np.array(ys), np.array(signers), np.array(clip_ids)


def save_clip(path: Path, landmarks, valid, handedness, label, signer, fps, width, height):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, landmarks=np.asarray(landmarks, np.float32),
                        valid=np.asarray(valid, bool),
                        handedness=np.array([h or "" for h in handedness]),
                        label=label, signer=signer, fps=fps, width=width, height=height)
