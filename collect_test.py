"""Collect a frozen-checkpoint word test. Never train or save video.

python collect_test.py --signer new_person_01 --plan-only
python collect_test.py --signer new_person_01

SPACE starts one trial after a countdown. Q exits, preserving completed trials.
Completed clips cannot be deleted or redone in this interface. A full clip with
poor tracking is still saved and scored. A new name does not prove a new person.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from asl.evaluation import DEFAULT_MODEL, ROOT, atomic_json, canonical_signer, inference_hashes, model_hashes, sha256


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def make_plan(model_dir, signer, clips, seed):
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    words = [label for label in meta["classes"] if label not in ("REST", "FINGERSPELL")]
    if canonical_signer(signer) in {canonical_signer(s) for s in meta.get("signers", [])}:
        raise ValueError("Signer ID is already in the training metadata. Use a genuinely held-out participant.")
    labels = np.repeat(words, clips).tolist()
    np.random.default_rng(seed).shuffle(labels)
    return {"protocol_version": 1, "created_utc": now_utc(), "measurement": "new recorded-keypoint test",
            "signer": signer, "signer_independence": "team must confirm the physical person was not a training signer",
            "seed": seed, "clips_per_word": clips, "frames_per_clip": 60,
            "word_classes": words, "model_hashes": model_hashes(model_dir), "inference_hashes": inference_hashes(),
            "video_saved": False, "completed_trial_selection": "all completed trials, regardless of tracking quality",
            "aborted_attempts": [], "trials": [
                {"index": index, "label": label, "path": f"{signer}/{label}/trial_{index+1:03d}.npz",
                 "status": "pending"} for index, label in enumerate(labels)]}


def save_recording(path, frames, timestamps, label, signer, width, height, left_handed):
    t = len(frames)
    arrays = {"right": np.zeros((t, 21, 3), np.float32), "left": np.zeros((t, 21, 3), np.float32),
              "pose": np.zeros((t, 33, 4), np.float32), "right_ok": np.zeros(t, bool),
              "left_ok": np.zeros(t, bool), "pose_ok": np.zeros(t, bool)}
    for i, frame in enumerate(frames):
        for side, key in (("Right", "right"), ("Left", "left")):
            if side in frame["hands"]:
                arrays[key][i] = frame["hands"][side]
                arrays[key + "_ok"][i] = True
        if frame["pose"] is not None:
            arrays["pose"][i] = frame["pose"]
            arrays["pose_ok"][i] = True
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, **arrays, timestamps_ms=np.asarray(timestamps, np.float64),
                            label=label, signer=signer, width=width, height=height,
                            left_handed=left_handed)
    return int(np.count_nonzero(arrays["right_ok"] | arrays["left_ok"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", required=True, help="participant pseudonym; do not reuse a training participant")
    ap.add_argument("--data", type=Path, default=ROOT / "data_test")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--left-handed", action="store_true")
    ap.add_argument("--plan-only", action="store_true")
    args = ap.parse_args()
    signer = canonical_signer(args.signer)
    if not re.fullmatch(r"[a-z0-9_-]+", signer) or args.clips < 1:
        ap.error("Use a simple participant pseudonym (letters, digits, _ or -) and --clips >= 1.")
    manifest_path = args.data / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["signer"], manifest["clips_per_word"], manifest["seed"]) != (signer, args.clips, args.seed):
            ap.error("An existing test plan has different settings. Resume it or choose a new --data directory.")
        if manifest["model_hashes"] != model_hashes(args.model_dir):
            ap.error("The model changed after this test plan was frozen. Restore the checkpoint.")
        if manifest["inference_hashes"] != inference_hashes():
            ap.error("Inference code changed after this test plan was frozen. Restore the original test protocol.")
    else:
        if list(args.data.rglob("*.npz")):
            ap.error("This directory already contains clips without a plan. Choose a fresh --data directory.")
        manifest = make_plan(args.model_dir, signer, args.clips, args.seed)
        manifest["left_handed"] = args.left_handed
        atomic_json(manifest_path, manifest)
    if manifest.get("left_handed", False) != args.left_handed:
        ap.error("Handedness differs from the saved plan; resume with the original --left-handed setting.")
    pending = [trial for trial in manifest["trials"] if trial["status"] == "pending"]
    print(f"Plan: {len(manifest['trials'])} trials, {len(pending)} remaining; checkpoint frozen.", flush=True)
    if args.plan_only or not pending:
        return
    import cv2
    from asl.body_tracker import BodyTracker, draw_body
    from asl.words_config import CLASS_TIPS
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        cap.release()
        raise SystemExit(f"Cannot open camera {args.camera}. No clips were created. Try another camera index.")
    tracker = None
    title = "ASL held-out TEST collection - no prediction feedback"
    try:
        tracker = BodyTracker(mode="video")
        quit_requested = False
        for trial in pending:
            path = args.data / trial["path"]
            if path.exists():
                raise RuntimeError(f"Unregistered file already exists: {path}. It will not be overwritten.")
            started = None
            ready_until = None
            frames, timestamps = [], []
            while True:
                ok, frame = cap.read()
                if not ok:
                    if started is not None:
                        manifest["aborted_attempts"].append({"trial": trial["index"], "utc": now_utc(),
                                                            "frames": len(frames), "reason": "camera read failed"})
                        atomic_json(manifest_path, manifest)
                    raise RuntimeError("Camera stopped returning frames; completed recordings were preserved.")
                frame = cv2.flip(frame, 1)
                result = tracker.process(frame)
                current = time.monotonic()
                if ready_until is not None and current >= ready_until and started is None:
                    started = current
                if started is not None:
                    frames.append({"hands": {k: v.copy() for k, v in result.hands.items()},
                                   "pose": result.pose.copy() if result.pose is not None else None})
                    timestamps.append((current - started)*1000)
                display = frame.copy()
                draw_body(display, result)
                if started is not None:
                    state = f"RECORDING {len(frames)}/60: sign ONCE"
                elif ready_until is not None:
                    state = f"Get ready: {max(1, int(ready_until-current)+1)} - hands neutral"
                else:
                    state = "SPACE: record one trial     Q: save progress and quit"
                lines = [f"TEST {trial['index']+1}/{len(manifest['trials'])}: {trial['label']}",
                         state, CLASS_TIPS.get(trial["label"], "")[:72],
                         "Every complete trial is retained. No model predictions are shown."]
                for line_index, line in enumerate(lines):
                    location = (10, 27 + 25*line_index)
                    cv2.putText(display, line, location, cv2.FONT_HERSHEY_SIMPLEX, .50, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(display, line, location, cv2.FONT_HERSHEY_SIMPLEX, .50, (255, 255, 255), 1, cv2.LINE_AA)
                cv2.imshow(title, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    if ready_until is not None:
                        manifest["aborted_attempts"].append({"trial": trial["index"], "utc": now_utc(),
                                                            "frames": len(frames), "reason": "user exited mid-attempt"})
                        atomic_json(manifest_path, manifest)
                    quit_requested = True
                    break
                if key == ord(" ") and ready_until is None:
                    ready_until = current + 3
                if len(frames) >= 60:
                    height, width = frame.shape[:2]
                    hand_frames = save_recording(path, frames, timestamps, trial["label"], signer,
                                                 width, height, args.left_handed)
                    trial.update(status="recorded", sha256=sha256(path), recorded_utc=now_utc(),
                                 frames=60, frames_with_hands=hand_frames,
                                 duration_seconds=timestamps[-1]/1000)
                    atomic_json(manifest_path, manifest)
                    print(f"Saved {trial['path']}; hands detected in {hand_frames}/60 frames", flush=True)
                    break
            if quit_requested:
                break
    finally:
        if tracker is not None:
            tracker.close()
        cap.release(); cv2.destroyAllWindows()
    completed = sum(trial["status"] == "recorded" for trial in manifest["trials"])
    print(f"Preserved {completed}/{len(manifest['trials'])} completed trials. No training was run.")


if __name__ == "__main__":
    main()
