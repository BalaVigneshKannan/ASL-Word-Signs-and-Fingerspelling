"""
Keypoint layout + feature engineering shared by training and the live demo.

Every frame is stored as a (50, 3) array of (x, y, confidence) in PIXELS,
using the OpenPose layout that How2Sign ships with:

    rows  0..7   upper body  (OpenPose BODY_25 joints 0..7)
                 0 nose, 1 neck, 2 R-shoulder, 3 R-elbow, 4 R-wrist,
                 5 L-shoulder, 6 L-elbow, 7 L-wrist
    rows  8..28  LEFT  hand, 21 points (signer's own left)
    rows 29..49  RIGHT hand, 21 points (signer's own right)

MediaPipe's 21 hand points use exactly the same order as OpenPose's hand
model, and the 7 body joints map 1:1 (neck = middle of the shoulders), so a
model trained on How2Sign's OpenPose keypoints can run on live MediaPipe
output without retraining.
"""
import numpy as np

N_BODY, N_HAND = 8, 21
N_POINTS = N_BODY + 2 * N_HAND          # 50
L_HAND = slice(N_BODY, N_BODY + N_HAND)
R_HAND = slice(N_BODY + N_HAND, N_POINTS)
CONF_THR = 0.1

# OpenPose body row -> MediaPipe pose index (row 1 'neck' is computed)
OP_FROM_MP_POSE = {0: 0, 2: 12, 3: 14, 4: 16, 5: 11, 6: 13, 7: 15}

# Fingertips (same index in OpenPose and MediaPipe hand models)
WRIST, INDEX_TIP, PINKY_TIP, MIDDLE_MCP = 0, 8, 20, 9


# ----------------------------------------------------------------- word model
def _safe_div(a, b):
    return a / b if b > 1e-6 else a * 0.0


def frame_features(frame):
    """(50,3) pixel keypoints -> 184-dim vector.

    * 100 values: all 50 points centred on the neck and scaled by shoulder
      width (position of the hands relative to the body).
    * 84 values: each hand centred on its wrist and scaled by its own size
      (hand shape, independent of where the hand is).
    Missing points (low confidence) become 0.
    """
    f = np.asarray(frame, dtype=np.float32)
    xy, conf = f[:, :2], f[:, 2]
    valid = conf > CONF_THR

    neck = xy[1] if valid[1] else (xy[2] + xy[5]) / 2 if (valid[2] and valid[5]) else None
    if neck is None:
        hv = valid[N_BODY:]
        neck = xy[N_BODY:][hv].mean(0) if hv.any() else np.zeros(2, np.float32)
    sw = np.linalg.norm(xy[2] - xy[5]) if (valid[2] and valid[5]) else 0.0
    if sw < 1e-3:
        sw = 100.0                              # fallback scale in pixels
    body = (xy - neck) / sw
    body[~valid] = 0.0

    shapes = []
    for sl in (L_HAND, R_HAND):
        h, hv = xy[sl], valid[sl]
        if hv[WRIST] and hv.sum() >= 10:
            rel = h - h[WRIST]
            size = np.linalg.norm(rel[MIDDLE_MCP]) or np.abs(rel).max()
            rel = _safe_div(rel, size)
            rel[~hv] = 0.0
        else:
            rel = np.zeros((N_HAND, 2), np.float32)
        shapes.append(rel.reshape(-1))
    return np.concatenate([body.reshape(-1), *shapes]).astype(np.float32)


FRAME_DIM = 184


def frames_features(seq):
    """Vectorised frame_features for a whole clip: (T,50,3) -> (T,184)."""
    f = np.asarray(seq, dtype=np.float32)
    if f.ndim != 3 or len(f) == 0:
        return np.zeros((0, FRAME_DIM), np.float32)
    xy, valid = f[..., :2], f[..., 2] > CONF_THR                  # (T,50,2) (T,50)
    sh_ok = valid[:, 2] & valid[:, 5]
    neck = np.where(valid[:, 1:2], xy[:, 1], (xy[:, 2] + xy[:, 5]) / 2)
    hv = valid[:, N_BODY:]
    hand_mean = (xy[:, N_BODY:] * hv[..., None]).sum(1) / np.maximum(hv.sum(1, keepdims=True), 1)
    neck = np.where((valid[:, 1] | sh_ok)[:, None], neck, hand_mean)
    sw = np.where(sh_ok, np.linalg.norm(xy[:, 2] - xy[:, 5], axis=-1), 0.0)
    sw = np.where(sw < 1e-3, 100.0, sw)
    body = (xy - neck[:, None]) / sw[:, None, None]
    body[~valid] = 0.0
    shapes = []
    for sl in (L_HAND, R_HAND):
        h, v = xy[:, sl], valid[:, sl]
        ok = v[:, WRIST] & (v.sum(1) >= 10)
        rel = h - h[:, WRIST:WRIST + 1]
        size = np.linalg.norm(rel[:, MIDDLE_MCP], axis=-1)
        size = np.where(size < 1e-6, np.abs(rel).reshape(len(f), -1).max(1) + 1e-6, size)
        rel = rel / size[:, None, None]
        rel[~v] = 0.0
        rel[~ok] = 0.0
        shapes.append(rel.reshape(len(f), -1))
    return np.concatenate([body.reshape(len(f), -1), *shapes], axis=1).astype(np.float32)


def sequence_features(seq):
    """(T,50,3) -> (T, 368): per-frame features + their frame-to-frame change."""
    x = frames_features(seq)
    dx = np.diff(x, axis=0, prepend=x[:1]) if len(x) else x
    return np.concatenate([x, dx], axis=1).astype(np.float32)


SEQ_DIM = 2 * FRAME_DIM


# --------------------------------------------------------------- letter model
LETTER_CLIP = 15            # frames per letter sample (~0.5 s at 30 fps)


def _hand_shape(hand_xy, mirror):
    rel = hand_xy - hand_xy[WRIST]
    if mirror:
        rel[:, 0] *= -1
    size = np.linalg.norm(rel[MIDDLE_MCP]) or 1.0
    return rel / size, size


def letter_features(hand_clip, mirror=False):
    """Fingerspelling features from a short clip of ONE hand.

    hand_clip: (T, 21, 2) pixel coordinates of the signing hand.
    mirror:    True for a left-handed signer -> features look right-handed.

    Returns 74 values = 42 (average hand shape over the middle of the clip)
                       + 32 (path of index tip and pinky tip, 8 steps each),
    so the static letters are told apart by shape and J / Z by motion.
    """
    clip = np.asarray(hand_clip, dtype=np.float32)
    T = len(clip)
    mid = clip[T // 4: max(T // 4 + 1, 3 * T // 4)]
    shape = np.mean([_hand_shape(h.copy(), mirror)[0] for h in mid], axis=0).reshape(-1)

    _, size = _hand_shape(clip[0].copy(), mirror)
    idx = np.linspace(0, T - 1, 8).round().astype(int)
    traj = []
    for tip in (INDEX_TIP, PINKY_TIP):
        p = clip[idx, tip, :].copy()
        p = (p - p[0]) / (size or 1.0)
        if mirror:
            p[:, 0] *= -1
        traj.append(p.reshape(-1))
    return np.concatenate([shape, *traj]).astype(np.float32)


LETTER_DIM = 74
