"""Record whole ASL word signs (both hands + body) with the webcam.

    python collect_words.py
    python collect_words.py --left-handed      # left-handed signers
    python collect_words.py --words SHRIMP,UNIVERSITY   # teach ANY new word

For every word in the vocabulary (asl/words_config.py) and REST it records
several 2-second clips. Sit so your head, shoulders and chest are in view.
Only keypoints are saved (data_words/<signer>/<WORD>/), never video.

Keys:  SPACE record   N/P next/previous word   R re-record word   F full screen   Q quit
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from asl import words_config as wc
from asl.body_tracker import BodyTracker, draw_body
from asl.window import open_window, toggle_fullscreen
from asl.word_data import save_word_clip


def put(img, text, org, scale=0.75, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def default_folder(root):
    """No --signer given: keep using the one personal folder already there (else "me")."""
    root = Path(root)
    found = [d.name for d in root.iterdir() if d.is_dir() and not d.name.startswith("public_")
             and any(d.glob("*/*.npz"))] if root.exists() else []
    return found[0] if len(found) == 1 else "me"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", default=None, help="optional folder label, e.g. person2 (never shown on screen)")
    ap.add_argument("--data", type=Path, default=wc.WORD_DATA_DIR,
                    help="folder for word recordings")
    ap.add_argument("--clips", type=int, default=10, help="clips per word (default 10)")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--words", default="", help="only these words, comma list, e.g. HELLO,YES")
    ap.add_argument("--left-handed", action="store_true", help="you sign with your left hand as the main hand")
    ap.add_argument("--fullscreen", action="store_true")
    args = ap.parse_args()

    labels = [w.strip().upper() for w in args.words.split(",") if w.strip()] or wc.WORD_CLASSES
    for w in [w for w in labels if w not in wc.WORD_CLASSES]:
        wc.add_custom_word(w)                       # any new word: added to your vocabulary
        print(f"New word added to the vocabulary: {w}  (saved in {wc.CUSTOM_WORDS_FILE.name})")
    labels = [w.replace(" ", "-") for w in labels]
    signer = (args.signer or default_folder(args.data)).strip().lower().replace(" ", "_")
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {args.camera}. Try --camera 1.")
    tracker = BodyTracker(mode="video")
    win = "ASL word collection"
    open_window(win, 1280, 960, args.fullscreen)

    def existing(label):
        return sorted((args.data / signer / label).glob("*.npz"))

    i = next((k for k, lab in enumerate(labels) if len(existing(lab)) < args.clips), 0)

    def grab():
        ok, frame = cap.read()
        if not ok:
            return None, None
        frame = cv2.flip(frame, 1)
        res = tracker.process(frame)
        return frame, res

    def show(frame, lines, color=(255, 255, 255)):
        for k, line in enumerate(lines):
            put(frame, line, (12, 30 + 28 * k), 0.65, color)
        cv2.imshow(win, frame)
        return cv2.waitKey(1) & 0xFF

    try:
        while 0 <= i < len(labels):
            label = labels[i]
            frame, res = grab()
            if frame is None:
                break
            draw_body(frame, res)
            tip = wc.CLASS_TIPS.get(label, "")
            key = show(frame, [f"word {i + 1}/{len(labels)}: {label}   clips {len(existing(label))}/{args.clips}",
                               f"hands: {len(res.hands)}   body: {'yes' if res.pose is not None else 'NO'}",
                               tip[:60], "SPACE record  N next  P prev  R redo  F full screen  Q quit"])
            if key in (ord("q"), 27):
                break
            if key == ord("n"):
                i += 1
            elif key == ord("p"):
                i = max(0, i - 1)
            elif key == ord("f"):
                toggle_fullscreen(win)
            elif key == ord("r"):
                for f in existing(label):
                    f.unlink()
            elif key == ord(" "):
                t_end = time.time() + 3
                while time.time() < t_end:
                    frame, res = grab()
                    if frame is None:
                        continue
                    draw_body(frame, res)
                    put(frame, str(int(t_end - time.time()) + 1), (frame.shape[1] // 2 - 30, 250), 4, (0, 200, 255), 6)
                    show(frame, [f"Get ready: {label}", "start each clip with hands down / neutral"])
                start = len(existing(label))
                for c in range(args.clips):
                    frames, w, h = [], 0, 0
                    while len(frames) < wc.CLIP_FRAMES:
                        frame, res = grab()
                        if frame is None:
                            break
                        h, w = frame.shape[:2]
                        frames.append({"hands": res.hands, "pose": res.pose})
                        draw_body(frame, res)
                        cv2.circle(frame, (25, frame.shape[0] - 25), 12, (0, 0, 255), -1)
                        action = "relax or move naturally" if label == wc.REST else "sign it once, smoothly"
                        show(frame, [f"RECORDING {label}  clip {c + 1}/{args.clips}",
                                     f"frame {len(frames)}/{wc.CLIP_FRAMES}  - {action}"], (80, 80, 255))
                    n_hand = sum(1 for f in frames if f["hands"])
                    if label == wc.REST or n_hand >= wc.MIN_VALID_FRAMES:
                        save_word_clip(args.data / signer / label /
                                       f"{signer}_{label}_{start + c:03d}_{int(time.time())}.npz",
                                       frames, label, signer, w, h, args.left_handed)
                    else:
                        print(f"  clip {c + 1} for {label} skipped: hands visible in only {n_hand} frames")
                    t_pause = time.time() + 0.8
                    while time.time() < t_pause:
                        frame, res = grab()
                        if frame is not None:
                            show(frame, [f"{label}: clip {c + 1} done - hands down, get ready"], (120, 255, 120))
                print(f"{label}: {len(existing(label))} clips")
                if len(existing(label)) >= args.clips:
                    i += 1
    finally:
        tracker.close(); cap.release(); cv2.destroyAllWindows()
    total = len(list((args.data / signer).glob("*/*.npz")))
    print(f"Done. {total} word clips saved.")


if __name__ == "__main__":
    main()
