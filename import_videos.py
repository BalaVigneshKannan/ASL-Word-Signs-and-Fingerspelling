"""Add sign *videos* as training data (more people = works better for anyone).

    python import_videos.py videos_folder --mode words   --signer friends_set1
    python import_videos.py videos_folder --mode letters --signer friends_set1
    python import_videos.py videos_folder --mode words --signer-regex "^(\\w+?)_"

The folder must contain one sub-folder per label, with video files inside:
    videos_folder/HELLO/anna_01.mp4, videos_folder/HELLO/omar_02.mp4, ...
    videos_folder/A/..., videos_folder/REST/...          (letters mode)
Labels must exist in the vocabulary (asl/words_config.py for words, A-Z/REST for letters).

Signer names matter for honest "unseen signer" testing: give every person their own
name. Use --signer-regex to take it from the file name (first group), e.g.
"^(\\w+?)_" turns "anna_01.mp4" into signer "anna". Otherwise --signer is used for all.

You can film friends with a phone (with their permission): one sign per short
video, hands starting and ending down. Public datasets can be used too - check
their licence first. Only keypoints are stored, not the videos.
"""
import argparse
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np

from asl import config
from asl import words_config as wc

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def read_video(path, max_side=640):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        s = max_side / max(h, w)
        if s < 1:
            f = cv2.resize(f, (int(w * s), int(h * s)))
        frames.append(f)
    cap.release()
    return frames, fps


def resample(frames, fps, target=config.FPS_TARGET):
    """Bring every video to ~30 fps so signs have the same speed as webcam data."""
    if not frames or abs(fps - target) < 2:
        return frames
    n = max(1, int(round(len(frames) * target / fps)))
    idx = np.clip(np.round(np.linspace(0, len(frames) - 1, n)).astype(int), 0, len(frames) - 1)
    return [frames[i] for i in idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--mode", choices=["words", "letters"], required=True)
    ap.add_argument("--data", type=Path, help="destination data directory")
    ap.add_argument("--add-words", action="store_true", help="register new word labels from folder names")
    ap.add_argument("--signer", default="imported", help="signer name for all videos")
    ap.add_argument("--signer-regex", default=None, help="regex with one group taking the signer from the file name")
    ap.add_argument("--mirror", action="store_true", help="flip videos left-right (use if filmed with a non-mirrored camera and signers' dominant hand appears on the wrong side)")
    ap.add_argument("--max-per-label", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.folder)
    words = args.mode == "words"
    if args.add_words and not words:
        ap.error("--add-words requires --mode words")
    if not root.is_dir():
        ap.error(f"Video folder does not exist: {root}")
    classes = wc.WORD_CLASSES if words else config.CLASSES
    if words:
        from asl.body_tracker import BodyTracker
        from asl.word_data import save_word_clip
        out_root, min_valid = args.data or wc.WORD_DATA_DIR, wc.MIN_VALID_FRAMES
    else:
        from asl.data import save_clip
        from asl.hand_tracker import HandTracker
        out_root, min_valid = args.data or config.DATA_DIR, config.MIN_VALID_FRAMES
    rx = re.compile(args.signer_regex) if args.signer_regex else None
    kept = total = 0
    for sub in sorted(p for p in root.iterdir() if p.is_dir()):
        label = sub.name.upper().replace(" ", "-").replace("_", "-")
        if label in ("NOTHING", "NONE", "NEUTRAL"):
            label = config.REST
        if label not in classes and not args.add_words:
            print(f"skip folder {sub.name}: '{label}' is not in the {args.mode} vocabulary")
            continue
        files = sorted(f for f in sub.iterdir() if f.suffix.lower() in VIDEO_EXT)
        if args.max_per_label:
            files = files[: args.max_per_label]
        n_ok = 0
        for k, f in enumerate(files):
            total += 1
            signer = args.signer
            if rx:
                m = rx.search(f.stem)
                if m:
                    signer = m.group(1)
            signer = signer.lower().replace(" ", "_")
            frames, fps = read_video(f)
            frames = resample(frames, fps)
            if not frames:
                print(f"  cannot read {f.name}")
                continue
            if args.mirror:
                frames = [cv2.flip(x, 1) for x in frames]
            h, w = frames[0].shape[:2]
            name = f"{signer}_{label}_vid{k:04d}.npz"
            if words:
                source_id = hashlib.sha256(str(f.resolve()).encode("utf-8")).hexdigest()[:16]
                with BodyTracker(mode="video") as tr:
                    recs = []
                    for i, fr in enumerate(frames):
                        r = tr.process(fr, int(i * 1000 / config.FPS_TARGET))
                        recs.append({"hands": r.hands, "pose": r.pose})
                n_hand = sum(1 for r in recs if r["hands"])
                if label != wc.REST and n_hand < min_valid:
                    print(f"  {f.name}: hands found in only {n_hand} frames, skipped")
                    continue
                save_word_clip(out_root / signer / label / f"video_{source_id}.npz",
                               recs, label, signer, w, h)
                if label not in classes:
                    wc.add_custom_word(label)
            else:
                with HandTracker(mode="video") as tr:
                    lms, valid, hands = [], [], []
                    for i, fr in enumerate(frames):
                        r = tr.process(fr, int(i * 1000 / config.FPS_TARGET))
                        lms.append(r.landmarks if r.landmarks is not None else np.zeros((21, 3), np.float32))
                        valid.append(r.landmarks is not None); hands.append(r.handedness or "")
                if sum(valid) < min(min_valid, len(valid)):
                    print(f"  {f.name}: hand found in only {sum(valid)} frames, skipped")
                    continue
                save_clip(out_root / signer / label / name, lms, valid, hands, label, signer,
                          config.FPS_TARGET, w, h)
            n_ok += 1
        kept += n_ok
        print(f"{label}: {n_ok}/{len(files)} videos imported")
    print(f"Imported {kept} of {total} videos into {out_root}. Now retrain: "
          f"python {'train_words.py' if words else 'train.py'}")


if __name__ == "__main__":
    main()
