"""
MediaPipe tracker -> 50-point OpenPose-layout frames (see features.py).

Uses the MediaPipe *Tasks* API (HandLandmarker + PoseLandmarker), which works
on every mediapipe >= 0.10.14, including the newest releases that removed the
old `mp.solutions` API. The two small model files are downloaded once into
models/mediapipe/ on first run.
"""
import os
import urllib.request

import numpy as np

from .features import N_POINTS, OP_FROM_MP_POSE, L_HAND, R_HAND

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models", "mediapipe")
MODELS = {
    "hand_landmarker.task":
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task",
    "pose_landmarker_lite.task":
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
}

# Hand bones for drawing
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
              (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]
BODY_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7)]


def ensure_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    paths = {}
    for name, url in MODELS.items():
        p = os.path.join(MODEL_DIR, name)
        if not os.path.exists(p):
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, p)
        paths[name] = p
    return paths


class Tracker:
    """Call .process(bgr_frame) once per webcam frame -> (50,3) array."""

    def __init__(self, use_pose=True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self.mp = mp
        paths = ensure_models()
        mode = vision.RunningMode.VIDEO
        self.hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=paths["hand_landmarker.task"]),
            running_mode=mode, num_hands=2,
            min_hand_detection_confidence=0.5, min_tracking_confidence=0.5))
        self.pose = None
        if use_pose:
            self.pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=paths["pose_landmarker_lite.task"]),
                running_mode=mode, num_poses=1))
        self.ts = 0

    def process(self, bgr):
        import cv2
        h, w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        self.ts += 33
        out = np.zeros((N_POINTS, 3), np.float32)

        # ---- body
        lw = rw = None
        if self.pose is not None:
            pr = self.pose.detect_for_video(image, self.ts)
            if pr.pose_landmarks:
                lm = pr.pose_landmarks[0]
                for op_i, mp_i in OP_FROM_MP_POSE.items():
                    p = lm[mp_i]
                    vis = getattr(p, "visibility", 1.0) or 1.0
                    out[op_i] = (p.x * w, p.y * h, vis)
                if out[2, 2] > 0 and out[5, 2] > 0:
                    out[1] = ((out[2, 0] + out[5, 0]) / 2, (out[2, 1] + out[5, 1]) / 2,
                              min(out[2, 2], out[5, 2]))
                lw, rw = out[7, :2], out[4, :2]       # signer's left / right wrist

        # ---- hands
        hr = self.hands.detect_for_video(image, self.ts)
        hands = []
        for i, lm in enumerate(hr.hand_landmarks or []):
            pts = np.array([(p.x * w, p.y * h) for p in lm], np.float32)
            label = hr.handedness[i][0].category_name if hr.handedness else "Right"
            hands.append((pts, label))

        taken = set()
        for pts, label in hands:
            side = None
            if lw is not None and rw is not None:
                # Assign by which pose wrist is closer (robust to mirroring)
                dl, dr = np.linalg.norm(pts[0] - lw), np.linalg.norm(pts[0] - rw)
                side = "L" if dl < dr else "R"
            else:
                # MediaPipe labels assume a mirrored image; webcam frames are not.
                side = "R" if label == "Left" else "L"
            if side in taken:
                side = "L" if side == "R" else "R"
            taken.add(side)
            sl = L_HAND if side == "L" else R_HAND
            out[sl, :2] = pts
            out[sl, 2] = 1.0
        return out

    def close(self):
        self.hands.close()
        if self.pose:
            self.pose.close()


def draw(bgr, frame):
    import cv2
    f = frame
    for a, b in BODY_EDGES:
        if f[a, 2] > 0.1 and f[b, 2] > 0.1:
            cv2.line(bgr, tuple(map(int, f[a, :2])), tuple(map(int, f[b, :2])), (200, 200, 200), 2)
    for sl, col in ((L_HAND, (255, 170, 0)), (R_HAND, (0, 200, 255))):
        h = f[sl]
        if h[0, 2] > 0:
            for a, b in HAND_EDGES:
                cv2.line(bgr, tuple(map(int, h[a, :2])), tuple(map(int, h[b, :2])), col, 2)
            for p in h:
                cv2.circle(bgr, tuple(map(int, p[:2])), 3, (255, 255, 255), -1)
    return bgr


def signing_hand(frame, prefer="R"):
    """Return (21,2) points of the signing hand and whether it is the left hand."""
    order = [("R", R_HAND), ("L", L_HAND)] if prefer == "R" else [("L", L_HAND), ("R", R_HAND)]
    for side, sl in order:
        if frame[sl][0, 2] > 0:
            return frame[sl, :2].copy(), side == "L"
    return None, None
