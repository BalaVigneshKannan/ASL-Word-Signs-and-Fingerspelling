"""
Convert How2Sign keypoints + English sentences into one .npz used by train_words.py.

--keypoints can be the downloaded archive itself (.zip / .tar.gz) or an
extracted folder: the archive is read directly, no unzipping needed.

    python scripts/prepare_how2sign.py --csv  H2S/how2sign_val.csv \
        --keypoints H2S/val_2D_keypoints.tar.gz --out data/how2sign_val.npz

Use the ORIGINAL (not re-aligned) translation CSV: the keypoint clips were cut
with the original timestamps. --limit N keeps only the first N matching clips.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.how2sign import read_csv, iter_clips, tokenize  # noqa: E402


def name_variants(n):
    return {n, n + "-rgb_front", n.replace("-rgb_front", "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--keypoints", required=True, help="keypoint archive (.zip/.tar.gz) or extracted folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stride", type=int, default=2, help="keep every Nth frame (How2Sign is ~24 fps)")
    ap.add_argument("--max-frames", type=int, default=400, help="skip clips longer than this after stride")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    sent_of = {}
    for name, sent in read_csv(a.csv):
        for v in name_variants(name):
            sent_of[v] = sent
    n_csv = len(read_csv(a.csv))
    print(f"{n_csv} sentences in CSV. Reading keypoints from {a.keypoints} ...")

    seqs, sents, names = [], [], []
    seen = empty = too_long = 0
    t0 = time.time()
    for name, clip in iter_clips(a.keypoints, wanted=lambda n: n in sent_of, stride=a.stride):
        seen += 1
        sent = sent_of[name]
        hands_seen = (clip[:, 8:, 2] > 0.1).any(1).mean() if len(clip) else 0
        if len(clip) < 8 or hands_seen < 0.3 or not tokenize(sent):
            empty += 1
            continue
        if len(clip) > a.max_frames:
            too_long += 1
            continue
        seqs.append(clip.astype(np.float16))
        sents.append(sent)
        names.append(name)
        if a.limit and len(seqs) >= a.limit:
            break
    print(f"Matched {seen} clips in {time.time() - t0:.0f}s")

    if not seqs:
        sys.exit("No clips matched the CSV. Check that the CSV and keypoints are the same split.")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    np.savez_compressed(a.out, seqs=np.array(seqs, dtype=object), sents=np.array(sents), names=np.array(names))
    print(f"Saved {len(seqs)} clips -> {a.out}")
    print(f"Skipped: {n_csv - seen} with no keypoints, {empty} empty/no hands, {too_long} too long")


if __name__ == "__main__":
    main()
