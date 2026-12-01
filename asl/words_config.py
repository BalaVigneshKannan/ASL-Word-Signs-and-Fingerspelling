"""Settings for word-sign mode (whole ASL signs, both hands + body position).

Edit VOCAB to choose the signs your team records. Every sign must be recorded by
the team with collect_words.py before it can be recognised.
"""
from . import config

WORD_DATA_DIR = config.ROOT / "data_words"     # data_words/<signer>/<WORD>/<clip>.npz
WORD_MODEL_DIR = config.MODEL_DIR / "words"
POSE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
                  "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task")
POSE_MODEL_PATH = config.MODEL_DIR / "pose_landmarker_lite.task"

# Default vocabulary: common, visually distinct signs that make short sentences, e.g.
#   "HELLO MY NAME ...", "PLEASE HELP ME", "I LOVE NOODLES", "I STUDY C-S".
# The short descriptions are reminders only - check each sign on Lifeprint /
# Handspeak and make sure the whole team signs it the same way.
# Anything NOT in this list is fingerspelled letter by letter (names, CS, SHRIMP, AM ...).
VOCAB = {
    "HELLO":     "flat hand at the forehead, move outward like a salute",
    "THANK-YOU": "flat hand, fingertips at the chin, move forward and down",
    "PLEASE":    "flat hand on the chest, circle",
    "SORRY":     "fist (A/S hand) on the chest, circle",
    "YES":       "fist, nod it up and down (wrist bends)",
    "NO":        "index + middle finger snap down onto the thumb",
    "HELP":      "thumb-up fist resting on the other flat palm, lift both",
    "MY":        "flat hand pressed on your chest",
    "NAME":      "two H hands (index+middle), tap the top one on the other twice",
    "YOU":       "point at the camera",
    "I":         "point at your own chest (same sign as ME)",
    "WHAT":      "both palms up, small side-to-side shake",
    "GOOD":      "fingertips at the chin, move down onto the other palm",
    "WANT":      "both hands clawed, palms up, pull toward you",
    "EAT":       "flat-O hand (fingertips together) taps the mouth",
    "DRINK":     "C hand at the mouth, tilt like drinking from a cup",
    "LOVE":      "both fists crossed over the chest (hugging)",
    "STUDY":     "other palm up; fingers point at it and wiggle",
    "NOODLES":   "both I hands (little fingers) together, move apart with a wiggle",
}
# How a recognised sign is written in the text (ASL glosses -> readable words).
# e.g. set "STUDY": "STUDYING" if you want that form in your demo sentence.
DISPLAY = {"THANK-YOU": "THANK YOU"}

FINGERSPELL = "FINGERSPELL"   # "I am fingerspelling now" - lets the demo switch to letters by itself
REST = "REST"                 # hands down / relaxed / between signs
NON_WORDS = (FINGERSPELL, REST)

# Your own extra words: one per line in data_words/custom_words.txt ("WORD | reminder").
# collect_words.py adds a line there automatically when you record a word that is
# not in VOCAB, e.g.  python collect_words.py --signer you --words SHRIMP,UNIVERSITY
CUSTOM_WORDS_FILE = WORD_DATA_DIR / "custom_words.txt"


def _load_custom():
    out = {}
    if CUSTOM_WORDS_FILE.exists():
        for line in CUSTOM_WORDS_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                w, _, tip = line.partition("|")
                w = w.strip().upper().replace(" ", "-")
                if w and w not in (FINGERSPELL, REST):
                    out[w] = tip.strip() or "your own sign (check Lifeprint / Handspeak)"
    return out


def add_custom_word(word: str, tip: str = ""):
    """Add a new word sign to the vocabulary (used by collect_words.py)."""
    word = word.strip().upper().replace(" ", "-")
    if not word or word in VOCAB or word in (FINGERSPELL, REST):
        return word
    CUSTOM_WORDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CUSTOM_WORDS_FILE, "a", encoding="utf-8") as f:
        f.write(f"{word} | {tip}\n")
    VOCAB[word] = tip or "your own sign (check Lifeprint / Handspeak)"
    WORD_CLASSES.insert(len(WORD_CLASSES) - 2, word)
    CLASS_TIPS[word] = VOCAB[word]
    return word


VOCAB.update({w: t for w, t in _load_custom().items() if w not in VOCAB})
WORD_CLASSES = list(VOCAB) + [FINGERSPELL, REST]
CLASS_TIPS = dict(VOCAB, **{
    FINGERSPELL: "fingerspell any letters for 2 s (your name, CS, ...) with your signing hand",
    REST: "hands down / in your lap, or relaxed movement - not a sign",
})


def display(label: str) -> str:
    return DISPLAY.get(label, label.replace("-", " "))


CLIP_FRAMES = 60       # one recorded clip = 60 frames (~2 s)
WINDOW = 40            # the word classifier sees the last 40 frames (~1.3 s)
WINDOW_STRIDE = 3
MIN_VALID_FRAMES = 20  # frames with at least one hand (REST clips are exempt)

# Decision rule for the live sentence demo (fixed, not learned)
EMA_ALPHA = 0.35
COMMIT_THRESHOLD = 0.85     # immediate add: very confident ...
COMMIT_FRAMES = 12          # ... for this many frames (otherwise decided at the end of the sign)
END_SENTENCE_NO_HANDS_S = 3.0   # (old demo) hands out of view this long -> sentence finished
