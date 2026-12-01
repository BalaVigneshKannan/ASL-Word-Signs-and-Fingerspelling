"""Frozen MediaPipe hand tracker (block 1 of the pipeline).

Wraps the MediaPipe Tasks HandLandmarker. Returns 21 hand keypoints in pixel
units (x*W, y*H, z*W) so that the aspect ratio of the frame does not distort
the hand shape, plus the handedness label and detection score.
"""
from __future__ import annotations

import ssl
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config


@dataclass
class HandResult:
    landmarks: np.ndarray | None      # (21, 3) float32 in pixels, or None if no hand
    handedness: str | None            # "Left" / "Right" as reported by MediaPipe
    score: float                      # handedness confidence (0 if no hand)
    ms: float                         # time spent in MediaPipe for this frame


def ensure_model(url: str, path, name: str = "model") -> Path:
    """Download an official MediaPipe model file once (into models/)."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 1_000_000:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading MediaPipe {name} model to {path} ...")
    try:
        import certifi  # installed with mediapipe; avoids certificate errors
        ctx = ssl.create_default_context(cafile=certifi.where())
    except Exception:
        ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(url, context=ctx, timeout=60) as r:
            path.write_bytes(r.read())
    except Exception as e:
        raise SystemExit(
            f"Could not download the MediaPipe {name} model.\n"
            f"Download it in a browser from:\n  {url}\n"
            f"and save it as:\n  {path}\n(error: {e})")
    return path


def ensure_hand_model(path: Path = config.HAND_MODEL_PATH) -> Path:
    return ensure_model(config.HAND_MODEL_URL, path, "hand")


class HandTracker:
    """MediaPipe HandLandmarker. mode="video" for webcam/video, "image" for photos."""

    def __init__(self, mode: str = "video", num_hands: int = 1,
                 det_conf: float = 0.5, presence_conf: float = 0.5, track_conf: float = 0.5,
                 model_path: Path | str | None = None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_path = Path(model_path) if model_path else ensure_hand_model()
        running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        opts = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=running,
            num_hands=num_hands,
            min_hand_detection_confidence=det_conf,
            min_hand_presence_confidence=presence_conf,
            min_tracking_confidence=track_conf,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(opts)
        self.mode = mode
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None) -> HandResult:
        """Run on one BGR frame (as returned by OpenCV)."""
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        t0 = time.perf_counter()
        if self.mode == "video":
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
            timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)  # must strictly increase
            self._last_ts = timestamp_ms
            res = self._landmarker.detect_for_video(image, timestamp_ms)
        else:
            res = self._landmarker.detect(image)
        ms = (time.perf_counter() - t0) * 1000
        if not res.hand_landmarks:
            return HandResult(None, None, 0.0, ms)
        lms = res.hand_landmarks[0]
        pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], dtype=np.float32)
        hd = res.handedness[0][0] if res.handedness else None
        return HandResult(pts, hd.category_name if hd else None,
                          float(hd.score) if hd else 1.0, ms)

    def close(self):
        if self._landmarker is not None:
            try:
                self._landmarker.close()
            except Exception:
                pass
            self._landmarker = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# 21-point hand skeleton, used for drawing
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw_hand(frame, pts, color=(0, 220, 255)):
    """Draw the 21 keypoints and skeleton on a BGR frame (in place)."""
    import cv2
    if pts is None:
        return
    p = pts[:, :2].astype(int)
    for a, b in HAND_EDGES:
        cv2.line(frame, tuple(p[a]), tuple(p[b]), color, 2, cv2.LINE_AA)
    for q in p:
        cv2.circle(frame, tuple(q), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(q), 3, (40, 40, 40), 1, cv2.LINE_AA)
