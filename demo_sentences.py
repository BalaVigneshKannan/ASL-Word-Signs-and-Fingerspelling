"""Live ASL -> text: fingerspelled letters AND whole word signs in one sentence,
both hands tracked, with a fully editable text box.

    python demo_sentences.py                    # AUTO mode (letters + words)
    python demo_sentences.py --mode letters     # fingerspelling only
    python demo_sentences.py --mode words       # word signs only
    python demo_sentences.py --alphabet-test    # sign A..Z, shows which letters it reads
    python demo_sentences.py --spell-test       # spell words, measures CER
    python demo_sentences.py --sentence-test    # sign sentences, measures WER / CER

Example: "I LOVE SHRIMP NOODLES, I AM STUDYING CS"
    sign I, LOVE (word signs) -> fingerspell S-H-R-I-M-P -> sign NOODLES -> type ","
    -> sign I -> fingerspell A-M -> sign STUDY -> fingerspell C-S
In AUTO mode the word model also recognises "FINGERSPELL" (you are spelling) and then
hands the signing hand to the letter model, so you can mix both without pressing keys.

Modes:  AUTO needs letter models (train.py) and word models with the FINGERSPELL class
(train_words.py). Press TAB to switch AUTO / LETTERS / WORDS at any time.

Keys (click the window first):
  arrows  move cursor (Up/Down = previous/next word)   Home/End  line start/end
  Backspace  delete left of cursor     Delete  delete right of cursor
  letters , . ? !  type a correction at the cursor     SPACE  space
  ENTER  new line (in a test: finish this item)        Ctrl+Z  undo
  TAB  mode    1 letter model   2 word model   3 speak   4 skeleton
  5  clear all  6 save text     7  full screen (also F11)   ESC  quit
New letters / words are inserted AT THE CURSOR, so you can move back and sign a missing word.
"""
import argparse
import csv
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from asl import config
from asl import words_config as wc
from asl.body_tracker import BodyTracker, draw_body, signing_hand
from asl.recognizer import Recognizer, TextDecoder, cer
from asl.textedit import KEY_ENTER, KEY_ESC, KEY_F11, KEY_TAB, TextBuffer, draw_text_box
from asl.ui import conf_bar, put, speak
from asl.window import open_window, toggle_fullscreen

PANEL_W = 400
TEXT_H = 230
SPELL_WORDS = ["CAT", "BITS", "HELLO", "DUBAI", "VISION", "JAZZ"]
SENTENCES = ["I LOVE SHRIMP NOODLES", "I AM STUDY CS", "HELLO MY NAME", "PLEASE HELP ME", "THANK YOU"]


def trained(model_dir, ext_tcn="tcn.pt"):
    meta = model_dir / "meta.json"
    if not meta.exists():
        return []
    names = json.loads(meta.read_text(encoding="utf-8")).get("models", [])
    return [n for n in names if (model_dir / (ext_tcn if n == "tcn" else f"{n}.joblib")).exists()]


def norm_words(s):
    for ch in ",.?!;:\"":
        s = s.replace(ch, " ")
    return s.upper().split()


def wer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[len(hyp)] / max(len(ref), 1)


class App:
    def __init__(self, args):
        self.args = args
        self.letter_models = trained(config.MODEL_DIR)
        self.word_models = trained(args.word_model_dir)
        if not self.letter_models and not self.word_models:
            raise SystemExit("No trained models. Run python train.py (letters) and/or python train_words.py (words).")
        lm = args.letter_model or (args.model if args.mode == "letters" else None)
        wm = args.word_model or (args.model if args.mode == "words" else None)
        self.rec_l = self._load_letters(lm) if self.letter_models else None
        self.rec_w = self._load_words(wm) if self.word_models else None
        self.dec_l = TextDecoder(self.rec_l.classes) if self.rec_l else None
        self.dec_w = None
        if self.rec_w:
            from asl.word_data import SentenceDecoder
            self.dec_w = SentenceDecoder(self.rec_w.classes)
        self.modes = []
        if self.rec_l and self.rec_w and wc.FINGERSPELL in self.rec_w.classes:
            self.modes.append("auto")
        if self.rec_l:
            self.modes.append("letters")
        if self.rec_w:
            self.modes.append("words")
        want = args.mode or self.modes[0]
        if want not in self.modes:
            print(self.why_missing(want))
            want = self.modes[0]
        self.mode = want
        self.fs_active = False
        self.buf = TextBuffer()
        self.message, self.message_until = "", 0.0
        if args.mode and args.mode != self.mode:
            self.flash(self.why_missing(args.mode), 6)

    # ------------------------------------------------------------- models
    def _load_letters(self, name):
        name = name if name in self.letter_models else ("tcn" if "tcn" in self.letter_models else self.letter_models[0])
        return Recognizer(name)

    def _load_words(self, name):
        from asl.word_data import WordRecognizer
        name = name if name in self.word_models else ("tcn" if "tcn" in self.word_models else self.word_models[0])
        return WordRecognizer(name, model_dir=self.args.word_model_dir, left_handed=self.args.left_handed)

    def why_missing(self, mode):
        if mode == "letters":
            return "Letters mode needs letter models: run python train.py"
        if mode == "words":
            return "Words mode needs word models: run python collect_words.py and python train_words.py"
        return ("AUTO mode needs letter models AND word models trained with the FINGERSPELL class: "
                "python collect_words.py --words FINGERSPELL, then python train_words.py")

    def flash(self, text, seconds=2.5):
        self.message, self.message_until = text, time.monotonic() + seconds
        print(text)

    def set_mode(self, mode):
        self.mode = mode
        self.fs_active = False
        if self.rec_w:
            self.rec_w.reset()
            self.dec_w.ema = None
            self.dec_w._reset_segment()
        if self.dec_l:
            self._reset_segment()
        if self.rec_l:
            self.rec_l.reset()
        self.flash(f"Mode: {mode.upper()}")

    def _reset_letter_decoder(self):
        self.dec_l.ema = None
        self.dec_l.cand, self.dec_l.count = None, 0

    # ------------------------------------------------------------- one frame
    END_NO_HAND = 5         # AUTO: frames without hands that end a spelled word
    WORD_SURE = 0.45        # AUTO: a word sign seen this confidently means "not fingerspelling"
    FS_SEEN = 0.30          # AUTO: or FINGERSPELL seen at least this confidently

    def _reset_segment(self):
        """AUTO mode: start collecting a new stretch of signing."""
        self.seg_letters, self.seg_fs, self.seg_word, self.rest_count = [], 0.0, 0.0, 0
        self.seg_n, self.no_hand_count, self.max_fs, self.max_word = 0, 0, 0.0, 0.0
        self.ignore_word = None
        if self.dec_l:
            self._reset_letter_decoder()
            self.dec_l.last_committed = None

    def step(self, res, now):
        """Recognise one frame; returns dict with what happened (for display + log)."""
        out = dict(added=None, pred=None, conf=0.0, top=[], f_ms=0.0, m_ms=0.0, active=None, source=None,
                   spelling="")
        prefer = "Left" if self.args.left_handed else "Right"
        hand_label, hand = signing_hand(res, prefer)
        if self.mode == "letters":
            probs_l, fl, ml = self.rec_l.push(hand, hand_label)
            out["f_ms"], out["m_ms"], out["active"] = fl, ml, hand_label
            typed = self.dec_l.update(probs_l, now)
            if typed == " ":
                if self.buf.insert_space():
                    out["added"], out["source"] = " ", "space"
            elif typed:
                self.buf.insert_letter(typed)
                out["added"], out["source"] = typed, "letter"
            top = [t for t in self.dec_l.top(3) if t[0] != config.REST]
        elif self.mode == "words":
            probs_w, fw, mw = self.rec_w.push(res)
            out["f_ms"], out["m_ms"] = fw, mw
            added = self.dec_w.update(probs_w, self.rec_w.hands_recent(), now)
            if added and added != "." and added not in wc.NON_WORDS:
                self.buf.insert_word(wc.display(added))
                out["added"], out["source"] = added, "word"
            top = self._word_top()
        else:
            top = self._step_auto(res, hand_label, hand, now, out)
        out["top"] = top
        if top:
            out["pred"], out["conf"] = top[0]
        return out

    def _word_top(self):
        if self.dec_w.ema is None:
            return []
        return [(wc.display(l), p) for l, p in self.dec_w.top(5) if l not in wc.NON_WORDS][:3]

    def _step_auto(self, res, hand_label, hand, now, out):
        """AUTO: both recognisers run on every frame.
        - a word sign is typed by the word decoder (as in WORDS mode);
        - letters are collected while the hand is up (a 'segment');
        - when the hands drop / rest, the segment is typed as a fingerspelled word
          if the word model thought 'FINGERSPELL' more than any word sign."""
        if not hasattr(self, "seg_letters"):
            self._reset_segment()
        probs_w, fw, mw = self.rec_w.push(res)
        probs_l, fl, ml = self.rec_l.push(hand, hand_label, classify=hand is not None)
        out["f_ms"], out["m_ms"] = fw + fl, mw + ml
        added = self.dec_w.update(probs_w, self.rec_w.hands_recent(), now)
        if added and added != "." and added not in wc.NON_WORDS:
            self.buf.insert_word(wc.display(added))
            out["added"], out["source"] = added, "word"
            self._reset_segment()                     # letters seen during a word sign are not kept
            self.ignore_word = added                  # the word just typed doesn't count against spelling
        if hand is not None:
            typed = self.dec_l.update(probs_l, now)
            if typed and typed != " ":
                self.seg_letters.append(typed)
        ema = self.dec_w.ema
        if ema is not None and res.hands:
            cls = self.rec_w.classes
            fs = float(ema[cls.index(wc.FINGERSPELL)])
            word = max((float(ema[i]) for i, c in enumerate(cls)
                        if c not in wc.NON_WORDS and c != self.ignore_word), default=0.0)
            self.seg_fs += fs
            self.seg_word += word
            self.seg_n += 1
            self.max_fs, self.max_word = max(self.max_fs, fs), max(self.max_word, word)
        self.no_hand_count = 0 if res.hands else self.no_hand_count + 1
        # letters count as a spelled word unless a real word sign was clearly seen
        spelled = bool(self.seg_letters) and self.seg_fs >= self.seg_word and (
            self.max_fs >= self.FS_SEEN or self.max_word < self.WORD_SURE)
        self.fs_active = spelled
        out["spelling"] = "".join(self.seg_letters)
        # a spelled word ends when the hand goes down
        ended = self.no_hand_count >= self.END_NO_HAND
        if ended and self.seg_n:
            # the last letter may still be "on its way" when the hand drops: keep it if it was clear
            d = self.dec_l
            if (d.cand and d.cand != config.REST and d.count >= 3 and d.cand != d.last_committed
                    and (self.seg_letters or self.max_word < self.WORD_SURE)):
                self.seg_letters.append(d.cand)
                spelled = self.seg_fs >= self.seg_word and (
                    self.max_fs >= self.FS_SEEN or self.max_word < self.WORD_SURE)
            if spelled:
                word = "".join(self.seg_letters)
                self.buf.insert_word(word)
                out["added"], out["source"] = word, "spelled"
            self._reset_segment()
        if self.fs_active and self.dec_l.ema is not None:
            out["active"] = hand_label
            return [t for t in self.dec_l.top(3) if t[0] != config.REST]
        return self._word_top()


def draw(app, frame, res, st):
    H, W = frame.shape[:2]
    canvas = np.full((H + TEXT_H + 60, W + PANEL_W, 3), (32, 30, 28), np.uint8)
    canvas[:H, :W] = frame
    p = canvas[:H, W:]
    put(p, "ASL live: letters + words", (16, 30), 0.7, (255, 255, 255), 2)
    mode = app.mode.upper()
    if app.mode == "auto":
        mode += "  (now: " + ("LETTERS" if app.fs_active else "WORDS") + ")"
    put(p, "mode: " + mode + "   [TAB]", (16, 56), 0.55, (0, 220, 255), 1)
    models = []
    if app.rec_l:
        models.append(f"letters {app.rec_l.name.upper()}")
    if app.rec_w:
        models.append(f"words {app.rec_w.name.upper()}")
    put(p, "  |  ".join(models) + f"   fps {st['fps']:.0f}", (16, 78), 0.45, (170, 170, 170))
    put(p, f"hands: {len(res.hands)}   body: {'yes' if res.pose is not None else '-'}", (16, 98), 0.45,
        (170, 170, 170))
    word = st["pred"] or "-"
    put(p, word, (16, 150), 1.6 if len(word) <= 6 else 1.0, (0, 220, 255) if st["pred"] else (90, 90, 90), 3)
    thr = config.COMMIT_THRESHOLD if (app.mode == "letters" or app.fs_active) else wc.COMMIT_THRESHOLD
    conf_bar(p, 16, 166, PANEL_W - 36, st["conf"], thr)
    put(p, "  ".join(f"{l}:{v:.2f}" for l, v in st["top"]), (16, 206), 0.45, (170, 170, 170))
    if st.get("spelling"):
        put(p, "spelling: " + st["spelling"], (16, 226), 0.55, (120, 255, 160), 1)
    y = 250
    if st.get("target"):
        put(p, f"Test {st['ti']}/{st['tn']}:  {st['target']}", (16, y), 0.6, (0, 220, 255), 2)
        put(p, "ENTER = done / skip", (16, y + 22), 0.45, (200, 200, 200))
        if st.get("last"):
            put(p, st["last"][:44], (16, y + 44), 0.45, (120, 255, 160))
        y += 70
    put(p, "Latency, ms (p50, last 60 frames)", (16, y), 0.5, (255, 255, 255))
    for k, (name, key) in enumerate([("MediaPipe hands+body", "lm_ms"), ("features", "f_ms"),
                                     ("classifiers", "m_ms"), ("total per frame", "proc_ms")]):
        v = st["lat"].get(key)
        col = (0, 220, 255) if key == "proc_ms" else (205, 205, 205)
        put(p, name, (16, y + 22 + 20 * k), 0.48, col)
        put(p, "-" if v is None else f"{v:7.1f}", (PANEL_W - 100, y + 22 + 20 * k), 0.48, col)
    if time.monotonic() < app.message_until:
        put(canvas, app.message[:90], (12, H - 14), 0.6, (80, 220, 255), 2)
    draw_text_box(canvas, app.buf, 12, H + 34, W + PANEL_W - 24, TEXT_H - 20,
                  title="Text  (arrows move, Backspace / Delete edit, type to correct, Ctrl+Z undo)")
    put(canvas, "TAB mode  ENTER new line  1 letter model  2 word model  3 speak  4 skeleton  5 clear  "
                "6 save  7 full screen  ESC quit", (12, H + TEXT_H + 44), 0.45, (160, 160, 160))
    return canvas


def main(default_mode=None, argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["auto", "letters", "words"], default=default_mode)
    ap.add_argument("--model", default=None, help="model for the chosen mode (svm, rf, mlp, tcn)")
    ap.add_argument("--letter-model", default=None)
    ap.add_argument("--word-model", default=None)
    ap.add_argument("--word-model-dir", type=Path, default=wc.WORD_MODEL_DIR)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--source", default=None, help="video file instead of the webcam")
    ap.add_argument("--left-handed", action="store_true", help="you sign with your left hand")
    ap.add_argument("--alphabet-test", action="store_true", help="sign A..Z one by one")
    ap.add_argument("--spell-test", action="store_true", help="spell words, CER")
    ap.add_argument("--words", default=",".join(SPELL_WORDS), help="comma list for --spell-test")
    ap.add_argument("--sentence-test", action="store_true", help="sign sentences, WER")
    ap.add_argument("--sentences", default="|".join(SENTENCES), help="sentences separated by |")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--headless", action="store_true", help="no window (testing)")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args(argv)
    if args.alphabet_test or args.spell_test:
        args.mode = args.mode or "letters"

    app = App(args)
    targets, kind = [], None
    if args.alphabet_test:
        targets, kind = list(config.LETTERS), "alphabet"
    elif args.spell_test:
        targets, kind = [w.strip().upper() for w in args.words.split(",") if w.strip()], "spell"
    elif args.sentence_test:
        targets, kind = [s.strip().upper() for s in args.sentences.split("|") if s.strip()], "sentence"

    cap = cv2.VideoCapture(args.source if args.source else args.camera)
    if args.source is None:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit("Cannot open the camera/video. Try --camera 1.")
    fps_file = cap.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = BodyTracker(mode="video", use_pose=app.rec_w is not None)
    win = "ASL live demo"
    if not args.headless:
        open_window(win, 1600, 1000, args.fullscreen)

    config.LOG_DIR.mkdir(exist_ok=True); config.RESULTS_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    log_path = config.LOG_DIR / f"latency_{stamp}_{app.mode}.csv"
    logf = open(log_path, "w", newline="", encoding="utf-8")
    log = csv.writer(logf)
    log.writerow(["frame", "time_s", "capture_ms", "landmark_ms", "feature_ms", "model_ms", "decode_ms",
                  "process_ms", "hand", "pred", "conf", "typed", "commit_ms"])
    hist = {k: deque(maxlen=60) for k in ["lm_ms", "f_ms", "m_ms", "proc_ms"]}
    fps_t = deque(maxlen=30)
    show_skel, n, ti, t_item = True, 0, 0, time.time()
    rows, last_info = [], ""
    streak, streak_t = None, None

    def finish_item(auto=False):
        nonlocal ti, t_item, last_info
        ref, hyp = targets[ti], app.buf.text.strip()
        row = dict(test=kind, target=ref, typed=hyp, cer=round(cer(ref, hyp), 3),
                   wer=round(wer(norm_words(ref), norm_words(hyp)), 3),
                   correct=int(hyp.endswith(ref) if kind == "alphabet" else norm_words(ref) == norm_words(hyp)),
                   seconds=round(time.time() - t_item, 2), mode=app.mode)
        rows.append(row)
        last_info = f"{ref} -> '{hyp}'  {'OK' if row['correct'] else 'X'}"
        print(f"  {last_info}  CER {row['cer']:.2f}  WER {row['wer']:.2f}")
        app.buf.clear()
        if app.dec_l:
            app._reset_letter_decoder()
            app.dec_l.last_committed = None
        ti += 1; t_item = time.time()

    try:
        while True:
            t_cap = time.perf_counter()
            ok, frame = cap.read()
            cap_ms = (time.perf_counter() - t_cap) * 1000
            if not ok:
                break
            t0 = time.perf_counter()
            if args.source is None:
                frame = cv2.flip(frame, 1)
            ts = int(n * 1000 / fps_file) if args.source else None
            res = tracker.process(frame, ts, want_pose=app.mode != "letters")
            now = n / fps_file if args.source else time.monotonic()
            t_d = time.perf_counter()
            st = app.step(res, now)
            dec_ms = (time.perf_counter() - t_d) * 1000 - st["f_ms"] - st["m_ms"]
            proc = (time.perf_counter() - t0) * 1000
            if st["pred"] != streak:
                streak, streak_t = st["pred"], now
            commit_ms = (now - streak_t) * 1000 if st["added"] and st["added"] != " " and streak_t else None
            if st["added"] and st["added"] != " ":
                print(f"  + {wc.display(st['added']) if st['source'] == 'word' else st['added']}"
                      f"   ({st['source']})   text: {app.buf.text}")
            lm = res.hand_ms + res.pose_ms
            for k, v in [("lm_ms", lm), ("f_ms", st["f_ms"]), ("m_ms", st["m_ms"]), ("proc_ms", proc)]:
                hist[k].append(v)
            fps_t.append(time.perf_counter())
            fps = (len(fps_t) - 1) / (fps_t[-1] - fps_t[0]) if len(fps_t) > 1 else 0.0
            log.writerow([n, round(time.time(), 3), round(cap_ms, 2), round(lm, 2), round(st["f_ms"], 3),
                          round(st["m_ms"], 3), round(max(dec_ms, 0.0), 3), round(proc, 2), int(bool(res.hands)),
                          st["pred"] or "", round(st["conf"], 3), st["added"] or "",
                          "" if commit_ms is None else round(commit_ms, 1)])
            n += 1
            # alphabet test: advance automatically when the right letter appears
            if kind == "alphabet" and ti < len(targets) and app.buf.text.strip().endswith(targets[ti]):
                finish_item(auto=True)
            if not args.headless:
                if show_skel:
                    draw_body(frame, res, st["active"])
                st.update(fps=fps, lat={k: float(np.median(v)) for k, v in hist.items() if v})
                if targets and ti < len(targets):
                    st.update(target=targets[ti], ti=ti + 1, tn=len(targets), last=last_info)
                cv2.imshow(win, draw(app, frame, res, st))
                key = cv2.waitKeyEx(1)
                if key == -1:
                    pass
                elif key in KEY_ESC:
                    break
                elif key in KEY_TAB:
                    app.set_mode(app.modes[(app.modes.index(app.mode) + 1) % len(app.modes)])
                elif key in KEY_ENTER:
                    if targets and ti < len(targets):
                        finish_item()
                        if ti == len(targets):
                            app.flash("Test finished - results saved when you quit (ESC)", 5)
                    else:
                        app.buf.insert("\n")
                elif key == ord(" "):
                    app.buf.insert(" ")
                elif key == ord("1") and app.rec_l:
                    nm = app.letter_models[(app.letter_models.index(app.rec_l.name) + 1) % len(app.letter_models)]
                    app.rec_l = app._load_letters(nm); app._reset_letter_decoder()
                    app.flash(f"Letter model: {nm.upper()}")
                elif key == ord("2") and app.rec_w:
                    nm = app.word_models[(app.word_models.index(app.rec_w.name) + 1) % len(app.word_models)]
                    app.rec_w = app._load_words(nm); app.dec_w.ema = None
                    app.flash(f"Word model: {nm.upper()}")
                elif key == ord("3"):
                    speak(app.buf.text)
                elif key == ord("4"):
                    show_skel = not show_skel
                elif key == ord("5"):
                    app.buf.clear()
                elif key == ord("6"):
                    p = config.RESULTS_DIR / f"transcript_{time.strftime('%Y%m%d_%H%M%S')}.txt"
                    p.write_text(app.buf.text + "\n", encoding="utf-8"); app.flash(f"Saved {p.name}")
                elif key == ord("7") or key in KEY_F11:
                    toggle_fullscreen(win)
                else:
                    app.buf.handle_key(key)
            if args.max_frames and n >= args.max_frames:
                break
    finally:
        tracker.close(); cap.release(); logf.close()
        if not args.headless:
            cv2.destroyAllWindows()
    if app.buf.text.strip():
        p = config.RESULTS_DIR / f"transcript_{stamp}.txt"
        p.write_text(app.buf.text + "\n", encoding="utf-8")
        print(f"Text saved: {p}")
    if rows:
        p = config.RESULTS_DIR / f"{kind}_test_{stamp}_{app.mode}.csv"
        with open(p, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        acc = np.mean([r["correct"] for r in rows])
        print(f"{kind} test: {sum(r['correct'] for r in rows)}/{len(rows)} correct ({acc:.0%}), "
              f"mean CER {np.mean([r['cer'] for r in rows]):.3f}, mean WER {np.mean([r['wer'] for r in rows]):.3f}  ({p})")
        if kind == "alphabet":
            bad = [r["target"] for r in rows if not r["correct"]]
            print("Letters to re-record:", " ".join(bad) if bad else "none")
    print(f"Final text: {app.buf.text!r}")
    print(f"{n} frames. Latency log: {log_path}  (summarise with: python benchmark.py)")


if __name__ == "__main__":
    main()
