"""
Record your own samples with the webcam.

LETTERS (needed: How2Sign has no letter labels)
    python scripts/collect.py letters --samples 40
    python scripts/collect.py letters --letters JZ --samples 40   # redo some letters

    For each letter: press SPACE, then hold the sign (or draw J / Z) while the
    bar fills. Each sample is a 15-frame clip of your signing hand.

WORDS / SENTENCES (optional, but makes the live demo much more reliable)
    python scripts/collect.py words --words hello thank_you my name what your_name --samples 20

    Each label is one recording: use _ to record a short phrase
    ("my_name" -> the words "my name"). Press SPACE to start, sign,
    SPACE to stop. Clips are saved in the same 50-point layout as How2Sign,
    so train_words.py can mix them with How2Sign.

Keys: SPACE start/stop   N skip to next label   Q quit
"""
import argparse
import os
import string
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.features import LETTER_CLIP  # noqa: E402
from src.tracker import Tracker, draw, signing_hand  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


def put(img, text, y, scale=0.8, col=(255, 255, 255)):
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)


def open_cam(i):
    cap = cv2.VideoCapture(i)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        sys.exit("Could not open the webcam. Try --camera 1")
    return cap


def collect_letters(a):
    out_root = os.path.join(ROOT, "data", "letters")
    tr, cap = Tracker(use_pose=False), open_cam(a.camera)
    try:
        for letter in a.letters.upper():
            os.makedirs(os.path.join(out_root, letter), exist_ok=True)
            have = len(os.listdir(os.path.join(out_root, letter)))
            n, recording, clip = 0, False, []
            while n < a.samples:
                ok, frame = cap.read()
                if not ok:
                    break
                kp = tr.process(frame)
                hand, is_left = signing_hand(kp, a.hand)
                view = cv2.flip(draw(frame.copy(), kp), 1)
                put(view, f"Letter {letter}   sample {n + 1}/{a.samples}   (saved before: {have})", 40, 1.0)
                hint = "move: draw the letter" if letter in "JZ" else "hold the handshape still"
                if recording:
                    if hand is not None:
                        clip.append(hand)
                    w = int(view.shape[1] * len(clip) / LETTER_CLIP)
                    cv2.rectangle(view, (0, view.shape[0] - 25), (w, view.shape[0]), (0, 200, 0), -1)
                    if len(clip) >= LETTER_CLIP:
                        np.savez(os.path.join(out_root, letter, f"{int(time.time() * 1000)}.npz"),
                                 hand=np.array(clip, np.float32), is_left=bool(is_left))
                        n += 1
                        clip = []
                        recording = a.continuous     # keep going, or wait for SPACE
                else:
                    put(view, f"SPACE = record ({hint})   N = next   Q = quit", 80, 0.7, (0, 255, 255))
                    if hand is None:
                        put(view, "No hand found", 120, 0.7, (0, 0, 255))
                cv2.imshow("collect letters", view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    return
                if k == ord("n"):
                    break
                if k == ord(" ") and not recording:
                    recording, clip = True, []
    finally:
        tr.close()
        cap.release()
        cv2.destroyAllWindows()


def collect_words(a):
    out_root = os.path.join(ROOT, "data", "words_own")
    tr, cap = Tracker(use_pose=True), open_cam(a.camera)
    try:
        for label in a.words:
            label = label.lower()
            os.makedirs(os.path.join(out_root, label), exist_ok=True)
            n, recording, clip = 0, False, []
            while n < a.samples:
                ok, frame = cap.read()
                if not ok:
                    break
                kp = tr.process(frame)
                view = cv2.flip(draw(frame.copy(), kp), 1)
                put(view, f'Sign: "{label.replace("_", " ")}"   sample {n + 1}/{a.samples}', 40, 1.0)
                if recording:
                    clip.append(kp)
                    put(view, f"REC {len(clip)} frames  - SPACE to stop", 80, 0.8, (0, 0, 255))
                    cv2.circle(view, (view.shape[1] - 40, 40), 15, (0, 0, 255), -1)
                else:
                    put(view, "Hands down, then SPACE = start   N = next   Q = quit", 80, 0.7, (0, 255, 255))
                cv2.imshow("collect words", view)
                k = cv2.waitKey(1) & 0xFF
                if k == ord("q"):
                    return
                if k == ord("n"):
                    break
                if k == ord(" "):
                    if recording and len(clip) >= 10:
                        np.save(os.path.join(out_root, label, f"{int(time.time() * 1000)}.npy"),
                                np.array(clip, np.float32))
                        n += 1
                    recording, clip = not recording, []
    finally:
        tr.close()
        cap.release()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)
    l = sub.add_parser("letters")
    l.add_argument("--letters", default=string.ascii_uppercase)
    l.add_argument("--samples", type=int, default=40)
    l.add_argument("--continuous", action="store_true", help="record samples back-to-back after one SPACE")
    w = sub.add_parser("words")
    w.add_argument("--words", nargs="+", required=True)
    w.add_argument("--samples", type=int, default=20)
    for p in (l, w):
        p.add_argument("--camera", type=int, default=0)
        p.add_argument("--hand", choices=["R", "L"], default="R", help="your dominant (signing) hand")
    a = ap.parse_args()
    collect_letters(a) if a.mode == "letters" else collect_words(a)


if __name__ == "__main__":
    main()
