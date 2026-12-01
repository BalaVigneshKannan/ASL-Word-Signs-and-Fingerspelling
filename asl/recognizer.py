"""Run-time recogniser used by the demo: frame buffer -> letter probabilities ->
smoothed decision -> typed text."""
from __future__ import annotations

import json
import time
from collections import deque
from pathlib import Path

import joblib
import numpy as np

from . import config
from .features import sequence_features, window_vector
from .models import TCNClassifier


class Recognizer:
    def __init__(self, model_name: str = "tcn", model_dir: Path = config.MODEL_DIR):
        model_dir = Path(model_dir)
        meta_path = model_dir / "meta.json"
        if not meta_path.exists():
            raise SystemExit(f"No trained models in {model_dir}. Run train.py first.")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.classes = self.meta["classes"]
        self.mode = self.meta.get("norm_mode", "full")
        self.window = self.meta.get("window", config.WINDOW)
        self.name = model_name
        if model_name == "tcn":
            self.model = TCNClassifier.load(model_dir / "tcn.pt")
        else:
            self.model = joblib.load(model_dir / f"{model_name}.joblib")
        self.buf_lms = deque(maxlen=self.window)
        self.buf_valid = deque(maxlen=self.window)
        self.buf_hand = deque(maxlen=self.window)

    def reset(self):
        self.buf_lms.clear(); self.buf_valid.clear(); self.buf_hand.clear()

    def push(self, landmarks, handedness, classify: bool = True):
        """Add one frame. Returns (probs or None, features_ms, model_ms).
        classify=False only stores the frame (keeps the window up to date)."""
        valid = landmarks is not None
        self.buf_lms.append(landmarks if valid else np.zeros((21, 3), np.float32))
        self.buf_valid.append(valid)
        self.buf_hand.append(handedness or "")
        v = np.array(self.buf_valid)
        need = min(config.MIN_VALID_FRAMES, self.window)
        if not valid or v.sum() < need or not classify:
            return None, 0.0, 0.0
        t0 = time.perf_counter()
        seq = sequence_features(np.stack(self.buf_lms), v, list(self.buf_hand), mode=self.mode)
        if len(seq) < self.window:
            seq = np.concatenate([np.repeat(seq[:1], self.window - len(seq), 0), seq])
        t1 = time.perf_counter()
        if self.name == "tcn":
            p = self.model.predict_proba(seq[None])[0]
        else:
            p = self.model.predict_proba(window_vector(seq)[None])[0]
        t2 = time.perf_counter()
        return p, (t1 - t0) * 1000, (t2 - t1) * 1000


class TextDecoder:
    """Fixed decision rule (no learning):
    - exponential moving average of the probabilities,
    - a letter is typed when its smoothed probability stays above a threshold
      for COMMIT_FRAMES frames,
    - the same letter is typed again only after the hand changes shape (or REST),
    - hand out of view for SPACE_AFTER_NO_HAND_S seconds -> a space.
    """

    def __init__(self, classes, alpha=config.EMA_ALPHA, threshold=config.COMMIT_THRESHOLD,
                 frames=config.COMMIT_FRAMES, space_after=config.SPACE_AFTER_NO_HAND_S):
        self.classes = classes
        self.alpha, self.threshold, self.frames, self.space_after = alpha, threshold, frames, space_after
        self.text = ""
        self.ema = None
        self.cand, self.count = None, 0
        self.last_committed = None
        self.no_hand_since = None
        self.committed_at = []          # (time, letter) for latency / logging

    def reset_text(self):
        self.text = ""
        self.last_committed = None

    def update(self, probs, now=None):
        """Feed one frame's probabilities (None if no prediction). Returns letter typed or None."""
        now = now if now is not None else time.monotonic()
        if probs is None:
            self.ema = None
            self.cand, self.count = None, 0
            if self.no_hand_since is None:
                self.no_hand_since = now
            elif (now - self.no_hand_since > self.space_after and self.text
                  and not self.text.endswith(" ")):
                self.text += " "
                self.last_committed = None
                return " "
            return None
        self.no_hand_since = None
        self.ema = probs if self.ema is None else self.alpha * probs + (1 - self.alpha) * self.ema
        k = int(np.argmax(self.ema))
        label = self.classes[k]
        if label == config.REST:
            self.last_committed = None
            self.cand, self.count = None, 0
            return None
        if self.ema[k] >= self.threshold:
            self.count = self.count + 1 if label == self.cand else 1
            self.cand = label
        else:
            self.cand, self.count = None, 0
            if self.last_committed is not None and self.ema[self.classes.index(self.last_committed)] < 0.5:
                self.last_committed = None      # hand changed shape: allow double letters later
        if self.cand and self.count >= self.frames and label != self.last_committed:
            self.text += label
            self.last_committed = label
            self.count = 0
            self.committed_at.append((now, label))
            return label
        return None

    def top(self, n=3):
        if self.ema is None:
            return []
        idx = np.argsort(self.ema)[::-1][:n]
        return [(self.classes[i], float(self.ema[i])) for i in idx]


def cer(ref: str, hyp: str) -> float:
    """Character error rate = (S + D + I) / N via Levenshtein distance."""
    ref, hyp = ref.upper().strip(), hyp.upper().strip()
    d = list(range(len(hyp) + 1))
    for i, rc in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, hc in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (rc != hc))
    return d[len(hyp)] / max(len(ref), 1)
