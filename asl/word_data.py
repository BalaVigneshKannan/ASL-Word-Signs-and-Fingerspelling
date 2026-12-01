"""Word-sign clips, training windows, the live word recogniser and the sentence decoder."""
from __future__ import annotations

import json
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from . import words_config as wc
from .word_features import (DELTA_DIM, FRAME_DIM, augment_clip, frame_vector, mirror_frame,
                            window_sequence, window_vector)


# ------------------------------------------------------------------ storage
def save_word_clip(path: Path, frames, label, signer, width, height, left_handed=False):
    """frames: list of BodyResult-like dicts {hands: {...}, pose: array|None}."""
    T = len(frames)
    right = np.zeros((T, 21, 3), np.float32); left = np.zeros((T, 21, 3), np.float32)
    pose = np.zeros((T, 33, 4), np.float32)
    r_ok = np.zeros(T, bool); l_ok = np.zeros(T, bool); p_ok = np.zeros(T, bool)
    for t, f in enumerate(frames):
        if "Right" in f["hands"]:
            right[t] = f["hands"]["Right"]; r_ok[t] = True
        if "Left" in f["hands"]:
            left[t] = f["hands"]["Left"]; l_ok[t] = True
        if f["pose"] is not None:
            pose[t] = f["pose"]; p_ok[t] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, right=right, left=left, pose=pose, right_ok=r_ok, left_ok=l_ok,
                        pose_ok=p_ok, label=label, signer=signer, width=width, height=height,
                        left_handed=left_handed)


@dataclass
class WordClip:
    path: Path
    signer: str
    label: str
    right: np.ndarray
    left: np.ndarray
    pose: np.ndarray
    r_ok: np.ndarray
    l_ok: np.ndarray
    p_ok: np.ndarray
    width: int
    height: int
    left_handed: bool


def load_word_clips(data_dir: Path = wc.WORD_DATA_DIR, classes=None) -> list[WordClip]:
    classes = classes or wc.WORD_CLASSES
    out = []
    for f in sorted(Path(data_dir).glob("*/*/*.npz")):
        z = np.load(f, allow_pickle=False)
        label = str(z["label"])
        if label not in classes:
            continue
        out.append(WordClip(f, str(z["signer"]), label, z["right"], z["left"], z["pose"],
                            z["right_ok"], z["left_ok"], z["pose_ok"], int(z["width"]),
                            int(z["height"]), bool(z["left_handed"])))
    return out


def clip_frame_vectors(right, left, pose, r_ok, l_ok, p_ok, width, height, left_handed):
    frames, tracks, last_pose = [], [], None
    for t in range(len(r_ok)):
        hands = {}
        if r_ok[t]:
            hands["Right"] = right[t]
        if l_ok[t]:
            hands["Left"] = left[t]
        p = pose[t] if p_ok[t] else None
        if left_handed:
            hands, p = mirror_frame(hands, p, width)
        v, tr, last_pose = frame_vector(hands, p, width, height, last_pose)
        frames.append(v); tracks.append(tr)
    return frames, tracks


def clip_windows(clip: WordClip, rng=None, augment=False, window=wc.WINDOW, stride=wc.WINDOW_STRIDE):
    right, left, pose = clip.right, clip.left, clip.pose
    r_ok, l_ok, p_ok = clip.r_ok, clip.l_ok, clip.p_ok
    if augment and rng is not None:
        right, left, pose = augment_clip(right, left, pose, rng, r_ok, l_ok)
        speed = rng.uniform(0.8, 1.25)
        idx = np.clip(np.round(np.arange(len(r_ok)) * speed).astype(int), 0, len(r_ok) - 1)
        right, left, pose, r_ok, l_ok, p_ok = right[idx], left[idx], pose[idx], r_ok[idx], l_ok[idx], p_ok[idx]
    frames, tracks = clip_frame_vectors(right, left, pose, r_ok, l_ok, p_ok,
                                        clip.width, clip.height, clip.left_handed)
    any_hand = r_ok | l_ok
    T = len(frames)
    starts = [0] if T <= window else range(0, T - window + 1, stride)
    out = []
    for s in starts:
        e = min(s + window, T)
        if clip.label != wc.REST and any_hand[s:e].sum() < min(wc.MIN_VALID_FRAMES, e - s):
            continue
        seq = window_sequence(frames[s:e], tracks[s:e])
        if len(seq) < window:
            seq = np.concatenate([np.repeat(seq[:1], window - len(seq), 0), seq])
        out.append(seq)
    return out


# ------------------------------------------------------------------ live recogniser
class WordRecognizer:
    """Keeps per-frame feature vectors of the last WINDOW frames and classifies the window."""

    def __init__(self, model_name="tcn", model_dir: Path = wc.WORD_MODEL_DIR, left_handed=False):
        from .models import TCNClassifier
        meta = Path(model_dir) / "meta.json"
        if not meta.exists():
            raise SystemExit(f"No trained word models in {model_dir}. Run: python train_words.py")
        self.meta = json.loads(meta.read_text(encoding="utf-8"))
        self.classes = self.meta["classes"]
        self.window = self.meta.get("window", wc.WINDOW)
        self.name = model_name
        self.model = (TCNClassifier.load(Path(model_dir) / "tcn.pt") if model_name == "tcn"
                      else joblib.load(Path(model_dir) / f"{model_name}.joblib"))
        self.left_handed = left_handed
        self.frames = deque(maxlen=self.window)
        self.tracks = deque(maxlen=self.window)
        self.hand_seen = deque(maxlen=self.window)
        self.last_pose = None

    def push(self, res):
        """res: BodyResult. Returns (probs or None, features_ms, model_ms)."""
        t0 = time.perf_counter()
        hands, pose = res.hands, res.pose
        if self.left_handed:
            hands, pose = mirror_frame(hands, pose, res.width)
        v, tr, self.last_pose = frame_vector(hands, pose, res.width, res.height, self.last_pose)
        self.frames.append(v); self.tracks.append(tr); self.hand_seen.append(bool(hands))
        if len(self.frames) < self.window // 2:
            return None, 0.0, 0.0
        seq = window_sequence(list(self.frames), list(self.tracks))
        if len(seq) < self.window:
            seq = np.concatenate([np.repeat(seq[:1], self.window - len(seq), 0), seq])
        t1 = time.perf_counter()
        p = (self.model.predict_proba(seq[None])[0] if self.name == "tcn"
             else self.model.predict_proba(window_vector(seq)[None])[0])
        t2 = time.perf_counter()
        return p, (t1 - t0) * 1000, (t2 - t1) * 1000

    def reset(self):
        self.frames.clear(); self.tracks.clear(); self.hand_seen.clear()
        self.last_pose = None

    def hands_recent(self, n=8):
        return any(list(self.hand_seen)[-n:])


class SentenceDecoder:
    """Fixed rule (no learning), segment based:
    - a *segment* is the stretch between two rests (REST predicted or hands down);
    - during a segment the smoothed probabilities of every word are summed;
    - when the segment ends, the word with the highest average probability is added
      if that average exceeds SEGMENT_THRESHOLD;
    - a word that is very confident for COMMIT_FRAMES frames is added immediately
      (continuous signing without pauses), and then not added again at segment end;
    - hands out of view for END_SENTENCE_NO_HANDS_S ends the sentence."""

    SEGMENT_THRESHOLD = 0.45
    MIN_SEGMENT_FRAMES = 6

    def __init__(self, classes):
        self.classes = classes
        self.non_word_idx = [classes.index(c) for c in wc.NON_WORDS if c in classes]
        self.words: list[str] = []
        self.sentences: list[str] = []
        self.ema = None
        self.cand, self.count = None, 0
        self.last = None
        self.no_hands_since = None
        self._reset_segment()

    def _reset_segment(self):
        self.seg_sum = None
        self.seg_len = 0
        self.seg_committed = None

    def _end_segment(self):
        added = None
        if self.seg_sum is not None and self.seg_len >= self.MIN_SEGMENT_FRAMES and self.seg_committed is None:
            avg = self.seg_sum / self.seg_len
            avg[self.non_word_idx] = 0
            k = int(np.argmax(avg))
            if avg[k] >= self.SEGMENT_THRESHOLD and self.classes[k] != self.last:
                added = self.classes[k]
                self.words.append(added)
        self.last = None
        self.cand, self.count = None, 0
        self._reset_segment()
        return added

    def update(self, probs, hands_visible, now):
        if not hands_visible:
            added = self._end_segment()
            if self.no_hands_since is None:
                self.no_hands_since = now
            elif now - self.no_hands_since > wc.END_SENTENCE_NO_HANDS_S and self.words:
                self.sentences.append(" ".join(self.words))
                self.words = []
                return "."
            return added
        self.no_hands_since = None
        if probs is None:
            return None
        self.ema = probs if self.ema is None else wc.EMA_ALPHA * probs + (1 - wc.EMA_ALPHA) * self.ema
        k = int(np.argmax(self.ema)); label = self.classes[k]
        if label in wc.NON_WORDS:            # REST or FINGERSPELL: not a word sign
            return self._end_segment()
        self.seg_sum = self.ema.copy() if self.seg_sum is None else self.seg_sum + self.ema
        self.seg_len += 1
        if self.ema[k] >= wc.COMMIT_THRESHOLD:
            self.count = self.count + 1 if label == self.cand else 1
            self.cand = label
        else:
            self.cand, self.count = None, 0
        if self.cand and self.count >= wc.COMMIT_FRAMES and label != self.last:
            self.words.append(label)
            self.last = label
            self.seg_committed = label
            return label
        return None

    def top(self, n=3):
        if self.ema is None:
            return []
        idx = np.argsort(self.ema)[::-1][:n]
        return [(self.classes[i], float(self.ema[i])) for i in idx]

    def text(self):
        return " ".join(self.words)


def wer(ref: list[str], hyp: list[str]) -> float:
    """Word error rate = (S + D + I) / N."""
    d = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, hw in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rw != hw))
    return d[len(hyp)] / max(len(ref), 1)
