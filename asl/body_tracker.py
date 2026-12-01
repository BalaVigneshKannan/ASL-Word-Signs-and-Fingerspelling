"""Frozen MediaPipe trackers for word-sign mode: up to two hands + upper body pose.

Returns, per frame, pixel coordinates (x*W, y*H, z*W) for each detected hand
("Left"/"Right" slot as labelled by MediaPipe) and the 33 body pose points.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from . import words_config as wc
from .hand_tracker import ensure_hand_model, ensure_model


@dataclass
class BodyResult:
    hands: dict = field(default_factory=dict)   # {"Right": (21,3), "Left": (21,3)} pixels
    pose: np.ndarray | None = None              # (33, 4) pixels + visibility, or None
    hand_ms: float = 0.0
    pose_ms: float = 0.0
    width: int = 0
    height: int = 0


class BodyTracker:
    def __init__(self, mode: str = "video", use_pose: bool = True):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._mp = mp
        running = vision.RunningMode.VIDEO if mode == "video" else vision.RunningMode.IMAGE
        self.mode = mode
        hand_opts = vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=str(ensure_hand_model())),
            running_mode=running, num_hands=2,
            min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5)
        self._hands = vision.HandLandmarker.create_from_options(hand_opts)
        self._pose = None
        if use_pose:
            pose_opts = vision.PoseLandmarkerOptions(
                base_options=mp_tasks.BaseOptions(
                    model_asset_path=str(ensure_model(wc.POSE_MODEL_URL, wc.POSE_MODEL_PATH, "pose"))),
                running_mode=running, num_poses=1,
                min_pose_detection_confidence=0.5, min_tracking_confidence=0.5)
            self._pose = vision.PoseLandmarker.create_from_options(pose_opts)
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int | None = None,
                want_pose: bool = True) -> BodyResult:
        h, w = frame_bgr.shape[:2]
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self.mode == "video":
            if timestamp_ms is None:
                timestamp_ms = int(time.monotonic() * 1000)
            timestamp_ms = max(int(timestamp_ms), self._last_ts + 1)
            self._last_ts = timestamp_ms
        out = BodyResult(width=w, height=h)

        t0 = time.perf_counter()
        hr = (self._hands.detect_for_video(image, timestamp_ms) if self.mode == "video"
              else self._hands.detect(image))
        out.hand_ms = (time.perf_counter() - t0) * 1000
        found = []
        for lms, hd in zip(hr.hand_landmarks or [], hr.handedness or []):
            pts = np.array([[p.x * w, p.y * h, p.z * w] for p in lms], np.float32)
            found.append((hd[0].category_name, float(hd[0].score), pts))
        if len(found) == 2 and found[0][0] == found[1][0]:
            # both hands got the same label: decide by position (more-right on screen = "Right")
            found.sort(key=lambda f: f[2][0, 0])
            found = [("Left", found[0][1], found[0][2]), ("Right", found[1][1], found[1][2])]
        for label, _, pts in found:
            out.hands[label] = pts

        if self._pose is not None and want_pose:
            t1 = time.perf_counter()
            pr = (self._pose.detect_for_video(image, timestamp_ms) if self.mode == "video"
                  else self._pose.detect(image))
            out.pose_ms = (time.perf_counter() - t1) * 1000
            if pr.pose_landmarks:
                out.pose = np.array([[p.x * w, p.y * h, p.z * w, getattr(p, "visibility", 1.0) or 0.0]
                                     for p in pr.pose_landmarks[0]], np.float32)
        return out

    def close(self):
        for m in (self._hands, self._pose):
            if m is not None:
                try:
                    m.close()
                except Exception:
                    pass
        self._hands = self._pose = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def signing_hand(res: BodyResult, prefer: str = "Right"):
    """The hand used for fingerspelling when one or two hands are visible:
    the raised one (wrist higher in the picture); if both are at the same height,
    the preferred (dominant) hand. Returns (label, landmarks) or (None, None)."""
    if not res.hands:
        return None, None
    if len(res.hands) == 1:
        return next(iter(res.hands.items()))
    items = sorted(res.hands.items(), key=lambda kv: kv[1][0, 1])      # smaller y = higher
    (l1, h1), (l2, h2) = items[0], items[1]
    scale = max(np.linalg.norm(h1[9, :2] - h1[0, :2]), 1.0)
    if abs(h1[0, 1] - h2[0, 1]) < 0.5 * scale:                          # about the same height
        return (prefer, res.hands[prefer]) if prefer in res.hands else (l1, h1)
    return l1, h1


POSE_EDGES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]


def draw_body(frame, res: BodyResult, active: str | None = None):
    import cv2
    from .hand_tracker import draw_hand
    if res.pose is not None:
        p = res.pose
        for a, b in POSE_EDGES:
            if p[a, 3] > 0.5 and p[b, 3] > 0.5:
                cv2.line(frame, tuple(p[a, :2].astype(int)), tuple(p[b, :2].astype(int)), (200, 160, 60), 2, cv2.LINE_AA)
        for i in (0, 2, 5, 9, 10):
            if p[i, 3] > 0.5:
                cv2.circle(frame, tuple(p[i, :2].astype(int)), 3, (200, 160, 60), -1, cv2.LINE_AA)
    colors = {"Right": (0, 220, 255), "Left": (255, 120, 220)}
    for label, pts in res.hands.items():
        draw_hand(frame, pts, colors.get(label, (0, 220, 255)))
        if label == active:                    # mark the hand being read for letters
            x0, y0 = pts[:, :2].min(0).astype(int) - 12
            x1, y1 = pts[:, :2].max(0).astype(int) + 12
            cv2.rectangle(frame, (x0, y0), (x1, y1), (0, 255, 120), 2, cv2.LINE_AA)
