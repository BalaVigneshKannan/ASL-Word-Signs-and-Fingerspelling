"""
Read How2Sign's English-translation CSV and B-F-H 2D keypoint clips.

Expected layout after you unzip the How2Sign downloads:

    <h2s_root>/
        how2sign_train.csv          (English Translation, tab-separated)
        train_2D_keypoints/openpose_output/json/<SENTENCE_NAME>/
            <SENTENCE_NAME>_000000000000_keypoints.json
            ...

The folder names inside the zip may differ slightly between releases, so the
loader searches for the json folder of each SENTENCE_NAME instead of relying
on one fixed path.

CSV columns used: SENTENCE_NAME and SENTENCE (VIDEO_ID, START/END are ignored).
Use the ORIGINAL (not re-aligned) translation CSV with the keypoint clips:
the clips were cut with the original timestamps.
"""
import csv
import glob
import json
import os
import re

import numpy as np

from .features import N_POINTS, N_BODY, N_HAND, L_HAND, R_HAND


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as fh:
        sample = fh.read(4096)
        fh.seek(0)
        delim = "\t" if sample.count("\t") > sample.count(",") else ","
        rows = list(csv.DictReader(fh, delimiter=delim))
    out = []
    for r in rows:
        r = {k.strip().upper(): (v or "").strip() for k, v in r.items() if k}
        if r.get("SENTENCE_NAME") and r.get("SENTENCE"):
            out.append((r["SENTENCE_NAME"], r["SENTENCE"]))
    return out


def index_json_dirs(kp_root):
    """Map clip folder name -> folder path for every folder that holds json frames."""
    idx = {}
    for d, _, files in os.walk(kp_root):
        if any(f.endswith(".json") for f in files):
            idx[os.path.basename(d)] = d
    return idx


def find_clip_dir(idx, name):
    for cand in (name, name + "-rgb_front", name.replace("-rgb_front", "")):
        if cand in idx:
            return idx[cand]
    return None


def _arr(person, key, n):
    a = np.asarray(person.get(key) or [], np.float32)
    if a.size != n * 3:
        return np.zeros((n, 3), np.float32)
    return a.reshape(n, 3)


def load_openpose_clip(clip_dir):
    """All json frames of one clip -> (T, 50, 3)."""
    files = sorted(glob.glob(os.path.join(clip_dir, "*.json")),
                   key=lambda p: int(re.findall(r"(\d+)_keypoints", p)[-1]) if re.findall(r"(\d+)_keypoints", p) else p)
    frames = []
    for fp in files:
        with open(fp) as fh:
            people = json.load(fh).get("people", [])
        f = np.zeros((N_POINTS, 3), np.float32)
        if people:
            p = people[0]
            body = _arr(p, "pose_keypoints_2d", 25)
            f[:N_BODY] = body[:N_BODY]
            f[L_HAND] = _arr(p, "hand_left_keypoints_2d", N_HAND)
            f[R_HAND] = _arr(p, "hand_right_keypoints_2d", N_HAND)
        frames.append(f)
    return np.stack(frames) if frames else np.zeros((0, N_POINTS, 3), np.float32)


_PUNCT = re.compile(r"[^a-z0-9' ]+")


def tokenize(sentence):
    s = sentence.lower().replace("’", "'")
    s = _PUNCT.sub(" ", s)
    return [w.strip("'") for w in s.split() if w.strip("'")]


# ------------------------------------------------------------------ archives
_FRAME_RE = re.compile(r"(\d+)_keypoints\.json$")


def _parse_frame(data):
    people = json.loads(data).get("people", [])
    f = np.zeros((N_POINTS, 3), np.float32)
    if people:
        p = people[0]
        f[:N_BODY] = _arr(p, "pose_keypoints_2d", 25)[:N_BODY]
        f[L_HAND] = _arr(p, "hand_left_keypoints_2d", N_HAND)
        f[R_HAND] = _arr(p, "hand_right_keypoints_2d", N_HAND)
    return f.astype(np.float16)


def iter_clips(path, wanted=None, stride=1, log_every=200000):
    """Yield (clip_name, (T,50,3) float16 array) from a keypoint folder, .zip or .tar(.gz).

    The archive does NOT need to be extracted. Frames are grouped by the folder
    they sit in (one folder per sentence clip) and sorted by frame number.
    `wanted`: optional function(name) -> bool to skip clips early.
    """
    import tarfile
    import zipfile

    clips = {}

    def add(member_path, read):
        if not member_path.endswith(".json"):
            return
        m = _FRAME_RE.search(member_path)
        if not m:
            return
        idx = int(m.group(1))
        if idx % stride:
            return
        name = os.path.basename(os.path.dirname(member_path))
        if wanted is not None and not wanted(name):
            return
        clips.setdefault(name, []).append((idx, _parse_frame(read())))

    n = 0
    if os.path.isdir(path):
        for d, _, files in os.walk(path):
            for fn in files:
                fp = os.path.join(d, fn)
                add(fp, lambda fp=fp: open(fp, "rb").read())
                n += 1
                if n % log_every == 0:
                    print(f"  read {n} frame files, {len(clips)} clips")
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                add(info.filename, lambda info=info: z.read(info))
                n += 1
                if n % log_every == 0:
                    print(f"  read {n} frame files, {len(clips)} clips")
    elif tarfile.is_tarfile(path):
        with tarfile.open(path, "r|*") as t:                    # streamed: no extraction
            for info in t:
                if info.isfile():
                    add(info.name, lambda info=info: t.extractfile(info).read())
                    n += 1
                    if n % log_every == 0:
                        print(f"  read {n} frame files, {len(clips)} clips")
    else:
        raise ValueError(f"{path} is not a folder, .zip or .tar archive")

    for name, frames in clips.items():
        frames.sort(key=lambda x: x[0])
        yield name, np.stack([f for _, f in frames])
