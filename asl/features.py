"""Landmark normalisation and feature extraction (fixed blocks of the pipeline).

Normalisation (Eq. 1 of the report):
    H~_t = (H_t - H_t,0) / max(s_t, eps)
where H_t,0 is the wrist and s_t is a palm-scale estimate (mean distance from the
wrist to the four finger knuckles). Left hands are mirrored so that left- and
right-handed signers produce the same shapes. In-plane rotation normalisation
is optional (an ablation), because some letters differ mainly in orientation
(G/Q, H/U, K/P).

Per-frame features (99 values):
    63  normalised 3D joint coordinates
    15  joint flexion angles (3 per finger)
    10  distances between the five fingertips
     8  thumb-tip distances to the index/middle/ring/little knuckles and middle joints
     3  palm normal (hand orientation)
Temporal features (66 values): frame-to-frame change of the 63 normalised
coordinates plus the wrist's own movement (needed for J and Z).
"""
from __future__ import annotations

import numpy as np

from . import config

EPS = 1e-6
TIPS = [4, 8, 12, 16, 20]
KNUCKLES = [5, 9, 13, 17]
# (a, b, c): angle at joint b between bones b->a and b->c
ANGLES = [(0, 1, 2), (1, 2, 3), (2, 3, 4),
          (0, 5, 6), (5, 6, 7), (6, 7, 8),
          (0, 9, 10), (9, 10, 11), (10, 11, 12),
          (0, 13, 14), (13, 14, 15), (14, 15, 16),
          (0, 17, 18), (17, 18, 19), (18, 19, 20)]
TIP_PAIRS = [(i, j) for k, i in enumerate(TIPS) for j in TIPS[k + 1:]]
THUMB_TO = [5, 6, 9, 10, 13, 14, 17, 18]

FRAME_DIM = 63 + 15 + 10 + 8 + 3     # 99
DELTA_DIM = 63 + 3                   # 66
SEQ_DIM = FRAME_DIM + DELTA_DIM      # 165, per-frame input of the temporal network
WINDOW_DIM = 2 * FRAME_DIM + 2 * DELTA_DIM  # 330, input of SVM / RF / MLP


def palm_scale(h: np.ndarray) -> float:
    return float(np.mean(np.linalg.norm(h[KNUCKLES] - h[0], axis=1)))


def normalize(h: np.ndarray, handedness: str | None = None, mode: str = "full",
              mirror_left: bool = True) -> tuple[np.ndarray, np.ndarray, float]:
    """Return (normalised 21x3 hand, wrist position, palm scale).

    mode: "full"   wrist-centred and scale-normalised (default, Eq. 1)
          "rotate" as full, plus in-plane rotation so wrist->middle knuckle points up
          "none"   no normalisation (ablation): raw pixel coordinates / 1000
    """
    h = np.asarray(h, dtype=np.float32).copy()
    if mirror_left and handedness == "Left":
        h[:, 0] = -h[:, 0]
    wrist = h[0].copy()
    s = max(palm_scale(h), EPS)
    if mode == "none":
        return h / 1000.0, wrist, s
    out = (h - wrist) / s
    if mode == "rotate":
        v = out[9, :2]
        ang = np.arctan2(v[0], -v[1])          # angle away from "up" (-y in image)
        c, si = np.cos(-ang), np.sin(-ang)
        rot = np.array([[c, -si], [si, c]], dtype=np.float32)
        out[:, :2] = out[:, :2] @ rot.T
    return out, wrist, s


def _angle(a, b, c):
    v1, v2 = a - b, c - b
    cosv = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + EPS)
    return np.arccos(np.clip(cosv, -1.0, 1.0)) / np.pi   # 0..1


def frame_features(hn: np.ndarray) -> np.ndarray:
    """99-dimensional feature vector of one normalised hand."""
    coords = hn.reshape(-1)
    angles = [_angle(hn[a], hn[b], hn[c]) for a, b, c in ANGLES]
    tipd = [np.linalg.norm(hn[i] - hn[j]) for i, j in TIP_PAIRS]
    thumbd = [np.linalg.norm(hn[4] - hn[j]) for j in THUMB_TO]
    n = np.cross(hn[5] - hn[0], hn[17] - hn[0])
    n = n / (np.linalg.norm(n) + EPS)
    return np.concatenate([coords, angles, tipd, thumbd, n]).astype(np.float32)


def sequence_features(lms: np.ndarray, valid: np.ndarray, handed: list | None = None,
                      mode: str = "full", mirror_left: bool = True) -> np.ndarray:
    """Per-frame features for a window: (T, 21, 3) landmarks -> (T, 165).

    Frames without a hand are filled with the last valid frame (they are rare
    inside a window because windows with too many gaps are skipped).
    """
    T = len(lms)
    feats = np.zeros((T, FRAME_DIM), np.float32)
    norm = np.zeros((T, 63), np.float32)
    wrists = np.zeros((T, 3), np.float32)
    scales = np.ones(T, np.float32)
    last = None
    first_valid = int(np.argmax(valid)) if valid.any() else 0
    for t in range(T):
        idx = t if valid[t] else (last if last is not None else first_valid)
        if valid[t]:
            last = t
        hd = handed[idx] if handed is not None else None
        hn, w, s = normalize(lms[idx], hd, mode, mirror_left)
        feats[t] = frame_features(hn)
        norm[t] = hn.reshape(-1)
        wrists[t] = w
        scales[t] = s
    d_norm = np.diff(norm, axis=0, prepend=norm[:1])
    ref = max(float(np.median(scales)), EPS)
    d_wrist = np.diff(wrists, axis=0, prepend=wrists[:1]) / ref   # movement in palm units
    if mode == "none":
        d_wrist = np.diff(wrists, axis=0, prepend=wrists[:1]) / 1000.0
    return np.concatenate([feats, d_norm, d_wrist], axis=1)


def window_vector(seq: np.ndarray) -> np.ndarray:
    """Aggregate a (T, 165) window into one 330-d vector for SVM / RF / MLP:
    mean and std of the shape features, mean and mean-absolute of the motion."""
    shape, motion = seq[:, :FRAME_DIM], seq[:, FRAME_DIM:]
    return np.concatenate([shape.mean(0), shape.std(0),
                           motion.mean(0), np.abs(motion).mean(0)]).astype(np.float32)


# ---------------------------------------------------------------- augmentation
PARENT = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 0, 13, 14, 15, 0, 17, 18, 19]
FINGER_OF = [-1] + [k for k in range(5) for _ in range(4)]      # joint -> finger 0..4


def vary_hand_shape(seq: np.ndarray, valid: np.ndarray, rng: np.random.Generator,
                    finger=0.10, palm=0.08, angle=18.0) -> np.ndarray:
    """Make a (T,21,3) hand sequence look like a *different person* / camera angle:
    each finger's bones get their own length factor, the palm its own width/length
    factor, and the hand is turned a little in 3D about the wrist (yaw, pitch, roll).
    The same random person is used for the whole clip."""
    f = rng.uniform(1 - finger, 1 + finger, 5)
    p = rng.uniform(1 - palm, 1 + palm)
    yaw, pitch, roll = np.deg2rad(rng.uniform(-angle, angle, 3) * [1, 1, 0.6])
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], np.float32)
    R = Rz @ Rx @ Ry
    out = seq.copy()
    for t in np.where(valid)[0]:
        h = seq[t]
        new = np.zeros_like(h)
        new[0] = h[0]
        for j in range(1, 21):
            bone = h[j] - h[PARENT[j]]
            k = p if PARENT[j] == 0 else f[FINGER_OF[j]]
            new[j] = new[PARENT[j]] + bone * k
        out[t] = (new - new[0]) @ R.T + new[0]
    return out.astype(np.float32)


def augment_landmarks(lms: np.ndarray, valid: np.ndarray, rng: np.random.Generator):
    """Training-time augmentation on raw (T,21,3) landmarks: small rotation,
    scaling, coordinate jitter and temporal resampling (speed change)."""
    T = len(lms)
    out = vary_hand_shape(lms, valid, rng)
    center = out[valid].reshape(-1, 3).mean(0) if valid.any() else out.reshape(-1, 3).mean(0)
    ang = np.deg2rad(rng.uniform(-12, 12))
    c, s = np.cos(ang), np.sin(ang)
    rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], np.float32)
    out = (out - center) @ rot.T * rng.uniform(0.9, 1.1) + center
    out[..., 0] = (out[..., 0] - center[0]) * rng.uniform(0.85, 1.2) + center[0]   # other webcams / aspect ratios
    scale = np.median(np.linalg.norm(out[:, 9] - out[:, 0], axis=1)) + EPS
    out = out + rng.normal(0, 0.03 * scale, out.shape).astype(np.float32)
    speed = rng.uniform(0.8, 1.25)
    idx = np.clip(np.round(np.arange(T) * speed + rng.uniform(0, 2)).astype(int), 0, T - 1)
    return out[idx].astype(np.float32), valid[idx]


def make_windows(n_frames: int, window: int = config.WINDOW, stride: int = config.WINDOW_STRIDE):
    if n_frames <= window:
        return [(0, n_frames)]
    return [(s, s + window) for s in range(0, n_frames - window + 1, stride)]
