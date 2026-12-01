"""
Real-time ASL reader: fingerspelled LETTERS and signed WORDS -> a sentence.

    python scripts/live_demo.py                 # uses the local classroom model when available
    python scripts/live_demo.py --hand L        # left-handed signer

Modes (press M to switch):
  LETTERS  hold each handshape still (draw J / Z); a letter is added when it is
           stable for a moment. Drop your hand for ~1 s to end the word.
  WORDS    sign one word, then drop both hands. ENTER finishes the segment.
           Pass --words-model to use an experimental How2Sign checkpoint.

Keys: M mode   SPACE space   BACKSPACE delete   C clear   S speak   Q quit
"""
import argparse
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.features import LETTER_CLIP, letter_features, sequence_features  # noqa: E402
from src.tracker import Tracker, draw, signing_hand  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
WORKSPACE = Path(ROOT).resolve().parent.parent
CLASSROOM_MODEL = WORKSPACE / "models" / "words_classroom_21"


def put(img, text, org, scale=0.8, col=(255, 255, 255), th=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def speak(text):
    def run():
        try:
            import pyttsx3
            e = pyttsx3.init()
            e.say(text)
            e.runAndWait()
        except Exception as ex:                     # pyttsx3 is optional
            print("Text-to-speech unavailable:", ex)
    threading.Thread(target=run, daemon=True).start()


class LetterReader:
    def __init__(self, path, prefer, stable=8, conf=0.55):
        import joblib
        self.model = joblib.load(path)
        self.prefer, self.stable, self.conf = prefer, stable, conf
        self.reset()

    def reset(self):
        self.buf, self.recent = deque(maxlen=LETTER_CLIP), deque(maxlen=self.stable)
        self.last_added, self.no_hand, self.low = None, 0, 0
        self.current = ("", 0.0)

    def step(self, kp):
        """Returns ('letter', X) / ('space', None) / (None, None)."""
        hand, is_left = signing_hand(kp, self.prefer)
        if hand is None:
            self.no_hand += 1
            self.buf.clear(), self.recent.clear()
            self.current = ("", 0.0)
            if self.no_hand == 30:                   # ~1 s without a hand -> end of word
                self.last_added = None
                return "space", None
            return None, None
        self.no_hand = 0
        self.buf.append(hand)
        if len(self.buf) < LETTER_CLIP:
            return None, None
        x = letter_features(np.array(self.buf), mirror=is_left)[None]
        proba = self.model.predict_proba(x)[0]
        k = int(proba.argmax())
        lab, p = self.model.classes_[k], float(proba[k])
        is_letter = len(lab) == 1 and "A" <= lab <= "Z"
        self.current = (lab, p)
        confident_letter = is_letter and p >= self.conf
        self.recent.append(lab if confident_letter else None)
        # A short unsure moment (relaxing the hand) re-arms the same letter, so "LL" works
        self.low = 0 if confident_letter else self.low + 1
        if self.low >= 5:
            self.last_added = None
        if len(self.recent) == self.stable and len(set(self.recent)) == 1 and self.recent[0]:
            if lab != self.last_added:
                self.last_added = lab
                self.recent.clear()
                return "letter", str(lab)
        return None, None


class WordReader:
    def __init__(self, path, stride=2, gap=12, min_len=10):
        import torch
        from src.models import load_tcn, greedy_ctc
        self.torch, self.greedy = torch, greedy_ctc
        self.model, self.vocab, self.mean, self.std = load_tcn(path)
        self.stride, self.gap, self.min_len = stride, gap, min_len
        self.reset()

    def reset(self):
        self.seg, self.idle, self.n = [], 0, 0

    def read(self):
        seq = np.array(self.seg[:: self.stride], np.float32)
        self.seg, self.idle = [], 0
        if len(seq) < self.min_len // self.stride:
            return []
        x = (sequence_features(seq) - self.mean) / self.std
        with self.torch.no_grad():
            lp = self.model(self.torch.from_numpy(x)[None].float())[0]
        return [w for w in self.vocab.decode(self.greedy(lp)) if w != "<unk>"]

    def step(self, kp):
        hands = kp[8:, 2].max() > 0
        if hands:
            self.seg.append(kp)
            self.idle = 0
        elif self.seg:
            self.idle += 1
            if self.idle >= self.gap:
                return self.read()
        return None

    @property
    def recording(self):
        return bool(self.seg) and self.idle == 0


class ClassroomWordReader:
    def __init__(self, model_dir, hand):
        sys.path.insert(0, str(WORKSPACE))
        from asl.word_data import SentenceDecoder, WordRecognizer
        from asl.words_config import NON_WORDS, display

        self.recognizer = WordRecognizer("tcn", model_dir=model_dir, left_handed=hand == "L")
        self.sign_count = len(set(self.recognizer.classes) - set(NON_WORDS))
        self.decoder_type = SentenceDecoder
        self.display = display
        self.reset()

    def reset(self):
        self.recognizer.reset()
        self.decoder = self.decoder_type(self.recognizer.classes)

    def step(self, result):
        probabilities, _, _ = self.recognizer.push(result)
        return self._words(self.decoder.update(probabilities, self.recording, time.monotonic()))

    def read(self):
        words = self._words(self.decoder.update(None, False, time.monotonic()))
        self.reset()
        return words

    def _words(self, added):
        return [self.display(added)] if added and added != "." else []

    @property
    def recording(self):
        return self.recognizer.hands_recent()


def main():
    ap = argparse.ArgumentParser()
    letters_path = os.path.join(ROOT, "models", "letters_robust.joblib")
    if not os.path.isfile(letters_path):
        letters_path = os.path.join(ROOT, "models", "letters_best.joblib")
    ap.add_argument("--letters-model", default=letters_path)
    ap.add_argument("--words-model", help="path to an experimental How2Sign word checkpoint")
    ap.add_argument("--hand", choices=["R", "L"], default="R")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--mode", choices=["letters", "words"], default=None)
    a = ap.parse_args()

    letters = LetterReader(a.letters_model, a.hand) if os.path.exists(a.letters_model) else None
    words_path = a.words_model or os.path.join(ROOT, "models", "words_tcn.pt")
    classroom = (not a.words_model and (CLASSROOM_MODEL / "meta.json").is_file()
                 and (CLASSROOM_MODEL / "tcn.pt").is_file()
                 and (WORKSPACE / "asl" / "word_data.py").is_file())
    if classroom:
        words = ClassroomWordReader(CLASSROOM_MODEL, a.hand)
    else:
        words = WordReader(words_path) if os.path.exists(words_path) else None
    if not letters and not words:
        sys.exit("No trained models found. Run train_letters.py and/or train_words.py first.")
    options = [mode for mode, reader in (("letters", letters), ("words", words)) if reader]
    mode = a.mode or ("words" if words else "letters")
    if mode not in options:
        ap.error(f"The {mode} model is unavailable.")
    word_status = f"classroom ({words.sign_count} signs)" if classroom else ("How2Sign" if words else "missing")
    print(f"Letters model: {'yes' if letters else 'missing'}   Words model: {word_status}")

    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        cap.release()
        sys.exit(f"Cannot open camera {a.camera}. Close other camera apps or try --camera 1.")
    tr = word_tracker = None
    text = ""
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            word_input = None
            if mode == "words" and classroom:
                from asl.body_tracker import BodyTracker, draw_body
                if word_tracker is None:
                    word_tracker = BodyTracker()
                view = cv2.flip(frame, 1)
                word_input = word_tracker.process(view)
                draw_body(view, word_input)
            else:
                if tr is None:
                    tr = Tracker(use_pose=True)
                kp = tr.process(frame)
                word_input = kp
                view = cv2.flip(draw(frame.copy(), kp), 1)

            if mode == "letters" and letters:
                ev, val = letters.step(kp)
                if ev == "letter":
                    text += val
                elif ev == "space" and text and not text.endswith(" "):
                    text += " "
            elif mode == "words" and words:
                got = words.step(word_input)
                if got:
                    text += ("" if not text or text.endswith(" ") else " ") + " ".join(got) + " "

            H, W = view.shape[:2]
            cv2.rectangle(view, (0, 0), (W, 60), (40, 40, 40), -1)
            mode_name = f"WORDS ({words.sign_count} SIGNS)" if mode == "words" and classroom else mode.upper()
            put(view, f"MODE: {mode_name}  (M to switch)", (15, 40), 0.9, (0, 255, 255))
            if mode == "letters" and letters and letters.current[0]:
                lab, p = letters.current
                put(view, f"{lab}  {p:.0%}", (W - 220, 45), 1.3, (0, 255, 0) if p >= letters.conf else (0, 165, 255), 3)
            if mode == "words" and words and words.recording:
                put(view, "reading...", (W - 220, 40), 0.9, (0, 0, 255))
            cv2.rectangle(view, (0, H - 70), (W, H), (255, 255, 255), -1)
            shown = text[-60:] + "_"
            cv2.putText(view, shown, (15, H - 25), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.imshow("ASL reader", view)

            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            elif k == ord("m"):
                reader = letters if mode == "letters" else words
                reader.reset()
                mode = options[(options.index(mode) + 1) % len(options)]
            elif k == ord(" "):
                text += " "
            elif k in (8, 127):
                text = text[:-1]
            elif k == ord("c"):
                text = ""
                reader = letters if mode == "letters" else words
                reader.reset()
            elif k == ord("s") and text.strip():
                speak(text.strip())
            elif k == 13 and mode == "words" and words:
                got = words.read()
                if got:
                    text += ("" if not text or text.endswith(" ") else " ") + " ".join(got) + " "
    finally:
        if tr is not None:
            tr.close()
        if word_tracker is not None:
            word_tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
