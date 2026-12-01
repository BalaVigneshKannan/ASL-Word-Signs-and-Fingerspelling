"""Shared settings for the ASL fingerspelling project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"          # recorded landmark clips: data/<signer>/<label>/<clip>.npz
MODEL_DIR = ROOT / "models"       # trained classifiers + the MediaPipe hand model
RESULTS_DIR = ROOT / "results"    # evaluation reports, confusion matrices
LOG_DIR = ROOT / "logs"           # per-frame latency logs from the demo

# 26 letters plus a "rest" class (relaxed / transitional hand), which stops the
# demo from typing a letter while the signer is moving between letters.
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
REST = "REST"
CLASSES = LETTERS + [REST]
MOTION_LETTERS = {"J", "Z"}       # need movement, not just a hand shape

# Recording and windowing
FPS_TARGET = 30
CLIP_FRAMES = 30                  # one recorded clip = 30 frames (~1 s)
WINDOW = 12                       # classifier sees the last 12 frames (~0.4 s): fast letter changes
WINDOW_STRIDE = 2                 # training windows taken every 2 frames inside a clip
MIN_VALID_FRAMES = 9              # a window needs at least this many frames with a hand

# MediaPipe hand landmarker (downloaded once into models/)
HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")
HAND_MODEL_PATH = MODEL_DIR / "hand_landmarker.task"

# Demo decision rule (fixed, not learned)
EMA_ALPHA = 0.5                   # smoothing of per-frame probabilities
COMMIT_THRESHOLD = 0.75           # smoothed probability needed to type a letter
COMMIT_FRAMES = 6                 # ... held for this many consecutive frames (~0.2 s)
SPACE_AFTER_NO_HAND_S = 1.2       # hand out of view this long -> insert a space

SEED = 0
