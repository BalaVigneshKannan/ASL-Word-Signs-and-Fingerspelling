"""
ONE COMMAND: download How2Sign -> prepare -> train the word model.

    python scripts/train_how2sign.py --quick      # Val split only (1.2 GB). Laptop-friendly.
    python scripts/train_how2sign.py --full       # Train + Val (~22 GB). Use a GPU / Google Colab.

Add your own word recordings to the training (recommended for the live demo):
    python scripts/train_how2sign.py --quick --own data/words_own

Already downloaded by hand? Put the files in H2S/ - they are found automatically.
Every step is skipped if its output already exists (delete the file to redo it).
"""
import argparse
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from download_how2sign import find_existing  # noqa: E402

PY = sys.executable


def run(args):
    print("\n>>> " + " ".join(os.path.basename(x) if x.endswith(".py") else x for x in args), flush=True)
    r = subprocess.run([PY] + args, cwd=ROOT)
    if r.returncode:
        sys.exit(f"Step failed (exit {r.returncode}).")


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--quick", action="store_true", help="Val split only, trained with a 90/10 split")
    g.add_argument("--full", action="store_true", help="Train split for training, Val split for validation")
    ap.add_argument("--h2s", default=os.path.join(ROOT, "H2S"))
    ap.add_argument("--own", default=None, help="add your recordings from collect.py words")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0, help="use only N clips per split (testing)")
    ap.add_argument("--no-download", action="store_true")
    a = ap.parse_args()

    splits = ["val"] if a.quick else ["train", "val"]

    # 1) download
    if not a.no_download:
        run([os.path.join("scripts", "download_how2sign.py"), "--splits", *splits, "--out", a.h2s])

    # 2) prepare
    prepared = {}
    for s in splits:
        csv, kp = find_existing(a.h2s, s, "csv"), find_existing(a.h2s, s, "keypoints")
        if not csv or not kp:
            sys.exit(f"Missing How2Sign {s} files in {a.h2s} (need the original-translation CSV "
                     f"and the 2D keypoints archive). See HOW_TO_RUN.txt.")
        out = os.path.join(ROOT, "data", f"how2sign_{s}.npz")
        if not os.path.exists(out):
            cmd = [os.path.join("scripts", "prepare_how2sign.py"), "--csv", csv, "--keypoints", kp, "--out", out]
            if a.limit:
                cmd += ["--limit", str(a.limit)]
            run(cmd)
        else:
            print(f"(prepared file exists, skipping: {out})")
        prepared[s] = out

    # 3) train
    cmd = [os.path.join("scripts", "train_words.py")]
    if a.quick:
        cmd += ["--train", prepared["val"], "--vocab-size", "1000", "--epochs", str(a.epochs or 40)]
    else:
        cmd += ["--train", prepared["train"], "--val", prepared["val"], "--epochs", str(a.epochs or 60)]
    if a.own:
        cmd += ["--own", a.own]
    run(cmd)
    print("\nAll done. Model: models/words_tcn.pt   Reports: reports/words_training.png, reports/words_results.txt")
    print("Next: python scripts/live_demo.py")


if __name__ == "__main__":
    main()
