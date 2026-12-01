"""Features for word signs: hand shapes, hand positions relative to the body,
the relation between the two hands, upper-body pose, and their movement.

Per frame (FRAME_DIM = 209):
  22  upper-body pose (nose, eyes, mouth, shoulders, elbows, wrists), x/y relative
      to the shoulder centre and divided by shoulder width
  2x92 for each hand slot (Right, Left):
       1 present flag, 2 palm position relative to the body, 1 hand size relative
       to shoulder width, 88 hand shape (63 normalised joints, 15 angles, 10 fingertip
       distances; same normalisation as letter mode)
   3  vector and distance between the two palms (zeros unless both are visible)
Motion (DELTA_DIM = 28): frame-to-frame change of pose (22), both palm positions (4)
and the between-palms vector (2).
"""
from __future__ import annotations

import numpy as np

from .features import frame_features, normalize

POSE_IDX = [0, 2, 5, 9, 10, 11, 12, 13, 14, 15, 16]
HAND_DIM = 1 + 2 + 1 + 88
FRAME_DIM = 22 + 2 * HAND_DIM + 3          # 209
DELTA_DIM = 22 + 4 + 2                     # 28
SEQ_DIM = FRAME_DIM + DELTA_DIM            # 237
WINDOW_DIM = 2 * FRAME_DIM + 2 * DELTA_DIM # 474
SLOTS = ("Right", "Left")
EPS = 1e-6


def body_frame(pose, width, height):
    """Shoulder centre and shoulder width; a fallback when no pose is available."""
    if pose is not None and pose[11, 3] > 0.3 and pose[12, 3] > 0.3:
        c = (pose[11, :2] + pose[12, :2]) / 2
        s = float(np.linalg.norm(pose[11, :2] - pose[12, :2]))
        if s > 10:
            return c, s
    return np.array([width / 2, height * 0.8], np.float32), max(width * 0.3, 1.0)


def mirror_frame(hands: dict, pose, width):
    """Left-handed signers: mirror everything so their dominant hand looks like a right hand."""
    out = {}
    for k, v in hands.items():
        v = v.copy(); v[:, 0] = width - v[:, 0]
        out["Left" if k == "Right" else "Right"] = v
    if pose is not None:
        pose = pose.copy(); pose[:, 0] = width - pose[:, 0]
        swap = list(range(33))
        for a, b in [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                     (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]:
            swap[a], swap[b] = b, a
        pose = pose[swap]
    return out, pose


def frame_vector(hands: dict, pose, width, height, last_pose=None):
    """One frame -> (209-d vector, motion-tracked values (28 before differencing), pose used)."""
    if pose is None:
        pose = last_pose                    # keep the body reference steady through short dropouts
    c, s = body_frame(pose, width, height)
    v = np.zeros(FRAME_DIM, np.float32)
    track = np.zeros(DELTA_DIM, np.float32)
    if pose is not None:
        pp = (pose[POSE_IDX, :2] - c) / s
        v[:22] = pp.reshape(-1)
        track[:22] = v[:22]
    palms = {}
    off = 22
    for k, slot in enumerate(SLOTS):
        h = hands.get(slot)
        if h is not None:
            palm = h[[0, 5, 9, 13, 17], :2].mean(0)
            hn, _, hs = normalize(h, None, "full", mirror_left=False)
            v[off] = 1.0
            v[off + 1:off + 3] = (palm - c) / s
            v[off + 3] = hs / s
            v[off + 4:off + HAND_DIM] = frame_features(hn)[:88]
            palms[slot] = (palm - c) / s
            track[22 + 2 * k:24 + 2 * k] = palms[slot]
        off += HAND_DIM
    if len(palms) == 2:
        d = palms["Left"] - palms["Right"]
        v[off:off + 2] = d
        v[off + 2] = float(np.linalg.norm(d))
        track[26:28] = d
    return v, track, pose


def window_sequence(frames: list[np.ndarray], tracks: list[np.ndarray]) -> np.ndarray:
    """Stack per-frame vectors and add motion: (T, 237)."""
    F = np.stack(frames)
    T = np.stack(tracks)
    D = np.diff(T, axis=0, prepend=T[:1])
    return np.concatenate([F, D], axis=1).astype(np.float32)


def window_vector(seq: np.ndarray) -> np.ndarray:
    shape, motion = seq[:, :FRAME_DIM], seq[:, FRAME_DIM:]
    return np.concatenate([shape.mean(0), shape.std(0), motion.mean(0),
                           np.abs(motion).mean(0)]).astype(np.float32)


def augment_clip(right, left, pose, rng, r_ok=None, l_ok=None):
    """A 'different person': other finger/palm proportions and hand angles (per hand),
    plus small rotation / scale / shift / jitter of everything, for the whole clip."""
    from .features import vary_hand_shape
    if r_ok is not None and right is not None:
        right = vary_hand_shape(right, r_ok, rng)
    if l_ok is not None and left is not None:
        left = vary_hand_shape(left, l_ok, rng)
    pts = [a for a in (right, left, pose[..., :3] if pose is not None else None) if a is not None]
    allp = np.concatenate([p.reshape(-1, 3) for p in pts])
    center = allp[np.abs(allp).sum(1) > 0].mean(0) if len(allp) else np.zeros(3)
    ang = np.deg2rad(rng.uniform(-8, 8)); sc = rng.uniform(0.9, 1.1)
    shift = rng.normal(0, 15, 3) * [1, 1, 0]
    R = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]], np.float32)

    def tf(a):
        if a is None:
            return None
        b = (a - center) @ R.T * sc + center + shift
        return (b + rng.normal(0, 1.5, b.shape)).astype(np.float32)
    right2, left2 = tf(right), tf(left)
    pose2 = None
    if pose is not None:
        pose2 = pose.copy(); pose2[..., :3] = tf(pose[..., :3])
    return right2, left2, pose2
