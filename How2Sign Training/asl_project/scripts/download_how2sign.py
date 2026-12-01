"""
Download the How2Sign files this project needs, from the official links on
https://how2sign.github.io/#download (Google Drive), into H2S/.

    python scripts/download_how2sign.py --splits val          # 1.2 GB  (quick start)
    python scripts/download_how2sign.py --splits train val    # ~22 GB  (full training)

Downloads per split:
    * English Translation (original) CSV
    * B-F-H 2D Keypoints clips, frontal view (archive, NOT extracted - not needed)

If Google Drive refuses ("too many users have downloaded this file"), open the
link printed on screen in your browser, download it by hand, put it in H2S/
and run this script again: files that already exist are skipped.

How2Sign licence: CC BY-NC 4.0 - research / non-commercial use only.
"""
import argparse
import glob
import json
import os
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")

# Google Drive file IDs from https://how2sign.github.io/#download
FILES = {
    "train": {"csv": "1lq7ksWeD3FzaIwowRbe_BvCmSmOG12-f", "keypoints": "1TBX7hLraMiiLucknM1mhblNVomO9-Y0r"},
    "val":   {"csv": "1aBQUClTlZB504JtDISJ0DJlbuYUZCGu3", "keypoints": "1JmEsU0GYUD5iVdefMOZpeWa_iYnmK_7w"},
    "test":  {"csv": "1ScxYnEjILZMn22qKjQj8Wyr_F0nha7kG", "keypoints": "1g8tzzW5BNPzHXlamuMQOvdwlHRa-29Vp"},
}


def drive_link(fid):
    return f"https://drive.google.com/file/d/{fid}/view"


def find_existing(out, split, kind):
    """Find a file for this split that is already in H2S/ (downloaded earlier or by hand)."""
    for p in sorted(glob.glob(os.path.join(out, "*"))):
        n = os.path.basename(p).lower()
        if split not in n or n.endswith((".part", ".json")):
            continue
        if kind == "csv" and n.endswith((".csv", ".tsv")) and "realigned" not in n:
            return p
        if kind == "keypoints" and "keypoint" in n and not n.endswith((".csv", ".tsv")):
            return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["val"], choices=list(FILES))
    ap.add_argument("--out", default=os.path.join(ROOT, "H2S"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    try:
        import gdown
    except ImportError:
        sys.exit("Please install gdown first:  pip install gdown")

    manifest_path = os.path.join(a.out, "manifest.json")
    manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
    for split in a.splits:
        manifest.setdefault(split, {})
        for kind in ("csv", "keypoints"):
            have = find_existing(a.out, split, kind)
            if have:
                print(f"[{split} {kind}] already here: {os.path.basename(have)}")
                manifest[split][kind] = have
                continue
            fid = FILES[split][kind]
            print(f"[{split} {kind}] downloading from {drive_link(fid)}")
            try:
                got = gdown.download(id=fid, output=a.out + os.sep, quiet=False)
            except Exception as e:                       # quota exceeded, no internet, ...
                print(f"  !! {type(e).__name__}: {str(e)[:200]}")
                got = None
            if not got:
                print(f"  !! Download failed. Open {drive_link(fid)} in your browser,"
                      f" save the file into {a.out} and run this again.")
                continue
            # keep a recognisable name so it is found next time
            base = os.path.basename(got).lower()
            if split not in base or (kind == "keypoints" and "keypoint" not in base):
                new = os.path.join(a.out, f"{split}_{'keypoints_' if kind == 'keypoints' else ''}{os.path.basename(got)}")
                os.replace(got, new)
                got = new
            manifest[split][kind] = got
    json.dump(manifest, open(manifest_path, "w"), indent=2)
    print(f"Done. File list saved in {manifest_path}")


if __name__ == "__main__":
    main()
