# ASL Reader: 21 ASL word signs + fingerspelling from a laptop webcam

BITS F459 Computer Vision, Mini Project Term II, **Team 05**
(Bala Vignesh Kannan, Aaliya Shaikh, Anantha Krishnan, Benjamin Kurien Philip), BITS Pilani Dubai Campus.

Code for the paper *Reading ASL Word Signs and Fingerspelling from a Laptop Webcam: A Small MediaPipe and
Temporal-ConvNet Pipeline and What Its Runs Show* (`paper/F459_TermII_Team_05.pdf`).

Pipeline: MediaPipe hand + pose landmarks, a 237-d body-relative feature per frame, a 333,590-weight temporal
ConvNet over 40-frame windows (21 signs + REST), a fixed hand-written sentence decoder, and a separate letter MLP
for fingerspelling. Only keypoints are used or stored; no video is included.

The 21 signs: HELLO, THANK-YOU, PLEASE, SORRY, YES, NO, HELP, MY, NAME, YOU, I, WHAT, GOOD, WANT, EAT, DRINK,
LOVE, STUDY, NOODLES, BOOK, MORE.

---

## 1. Quick start: reproduce the main results table

Requirements: Python 3.12 (64-bit), CPU only. The first dependency installation needs internet.
After installation, the main-table replay needs no dataset/model downloads or training.
Run every command from the repository root.

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

python reproduce_main_results.py
```

This is the exact command for the main results table (Table 3 in the paper). With no arguments it writes to
`results/main_results_reproduction/` (the folder must be new or empty; it is never overwritten).
It replays the 63 included test clips through the frozen model and decoder, compares the new predictions with the
saved evidence in `results/word_test/`, and writes `main_table.csv`, `main_table.tex`, `caption.txt` and
`reproduction_check.json`.

**Expected result** (matches `results/main_results/`, the saved copy from the paper's run):

| Method | N | Exact output | 95% Wilson CI | WER |
|---|---|---|---|---|
| Constant HELLO reference | 63 | 3/63 = 4.8% | 1.6-13.1% | 95.2% |
| Frozen TCN + released decoder | 63 | 35/63 = 55.6% | 43.3-67.2% | 44.4% |

`reproduction_check.json` should contain `"word_replay_matches_supplied_evidence": true`.

What this result is: recorded-landmark replay with known clip boundaries, from one signer ID (`new_person_01`).
It is **not** live end-to-end accuracy and does **not** show generalisation to unseen people.

---

## 2. Other commands

| Purpose | Command | Output |
|---|---|---|
| Decoder simulation (Fig. 3, Table 5), 5 fixed seeds | `python decoder_study.py --out results/decoder_reproduction` | CSVs, figures |
| Check simulation matches saved run | `python compare_studies.py results/decoder_study results/decoder_reproduction` | pass/fail comparison |
| Word replay, full report and confusion matrix | `python evaluate_words.py --data data_test --out results/word_test_reproduction` | `predictions.csv`, `summary.json`, `confusion_matrix.csv` |
| Compare two word replays | `python compare_word_tests.py results/word_test results/word_test_reproduction` | comparison |
| Unit tests | `python -m unittest discover -s tests -v` | 9 tests |
| Regenerate supplementary figures from saved evidence | `python paper/render_supplementary_figures.py` | figures only, no reruns |

`results/*reproduction*/` folders are git-ignored; the supplied evidence in `results/word_test/`,
`results/main_results/` and `results/decoder_study/` is never overwritten.

---

## 3. Live demo

The trained word model (`models/words_classroom_21/`, 1.3 MB), the letter model and the two MediaPipe model files are
included. Nothing is trained or downloaded to run the demo. A webcam is required.

```bash
# Words + letters in one sentence (the system in the paper); add --hand L for left-handed signers
python "How2Sign Training/asl_project/scripts/live_demo.py"

# Words only, with the sentence decoder
python demo_words.py --word-model-dir models/words_classroom_21 --word-model tcn
```

Windows shortcut: run `Setup.cmd` once, then `Run ASL Reader.cmd`.
Keys: `M` switch Words/Letters, `C` clear, `S` speak, `Q` quit.
Words mode: keep face, shoulders and hands in view, sign one word, then lower both hands briefly.
Letters mode: hold each handshape until the letter appears; trace J and Z; lower the hand to end a word.

---

## 4. Data: what is included, what is not, and where it comes from

**Included in this repository**

| Item | Location |
|---|---|
| 63 word-test clips (landmarks + timestamps, 3 per sign) and manifest | `data_test/` |
| Trained word TCN, its training metadata (class list, source signer IDs, normalisation statistics) | `models/words_classroom_21/` |
| Letter MLP | `How2Sign Training/asl_project/models/letters_robust.joblib` |
| MediaPipe model files (Hand Landmarker, Pose Landmarker lite) | `models/*.task` |
| Saved logs of the archived experiments | `results/historical/` |

**Not included** (licences, size, or lost): the training clips for the word model (`data_words/` holds only a
label list), the letter recordings, the ASLNow landmark pack, the How2Sign validation keypoints, and the original
52-clip word test and original decoder script, which were **lost** and are replaced, not recovered, by the 63-clip
test and the reconstructed simulation.

**Where the training data comes from**

| Source | Used for | Obtain from | Licence |
|---|---|---|---|
| ASL Citizen | word clips (27 signer IDs) | https://www.microsoft.com/en-us/research/project/asl-citizen/ | MSR, non-commercial |
| WLASL | word clips (20 signer IDs, 16 people) | https://github.com/dxli94/WLASL | C-UDA, academic |
| Own webcam recordings | REST clips, about 250 letter clips | `collect_words.py`, `How2Sign Training/asl_project/scripts/collect.py` | own recordings |
| ASLNow landmark pack | letters except J and Z | [Publisher's dataset](https://huggingface.co/datasets/sid220/asl-now-fingerspelling); training script: `How2Sign Training/asl_project/scripts/train_webcam_letters.py` | MIT; [upstream notice](licenses/ASLNow-MIT.txt) |
| How2Sign (validation split) | sentence-level CTC baseline | https://how2sign.github.io/ (`How2Sign Training/asl_project/scripts/download_how2sign.py`) | CC BY-NC 4.0 |

The training signer IDs, class list and window configuration are stored in
`models/words_classroom_21/meta.json`; exact source clip IDs are not recorded there.
Four WLASL IDs appear twice with different letter case (e.g. `WL115` / `wl115`); merge them before reporting any
signer-disjoint result.

The ASLNow publisher explicitly lists the dataset under the MIT licence. The letter model and its
derived figures are retained with the [copyright/permission notice](licenses/ASLNow-MIT.txt).
The original packed training input and exact dataset revision are unavailable, so its historical
provenance cannot be independently checked byte-for-byte. See [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt).

**Rebuilding the word training set** (labels come from `asl/words_config.py`; layout
`videos/<LABEL>/<signer>_<n>.mp4`):

```bash
python import_videos.py videos --mode words --signer-regex "^(\w+?)_"
python collect_words.py            # or record your own clips with the webcam
python train_words.py --models tcn # 30 epochs, AdamW, label smoothing 0.1; see --help
```

Retraining produces a different checkpoint (the paper's model was trained once; no seed variance is reported), so
retrained numbers will not match the paper exactly.

---

## 5. Which paper result is reproducible?

| Paper result | Status | How |
|---|---|---|
| Table 3, 63-clip word replay | **Reproducible** | `python reproduce_main_results.py` |
| Fig. 3 and Table 5, decoder study | **Reproducible** (synthetic, fixed seeds) | `python decoder_study.py --out results/decoder_reproduction` |
| Weights / MACs of the word TCN | Checkable from the checkpoint | `models/words_classroom_21/words_report.md` |
| Table 4, CPU timings | Archived, **not rerun** | same report; saved log only |
| Letter SVM / RF / MLP (47/50, 50/50, 50/50) | Archived log only | `results/historical/letters_results.txt`; recordings and baseline checkpoints are missing |
| How2Sign CTC baseline, WER 96.4% (Fig. 2) | Archived log only | `results/historical/how2sign_results.txt`; evaluation inputs are missing |
| Original 52-clip word test | **Lost, not reproduced** | superseded by the 63-clip test |

Parsing a saved log is not rerunning an experiment; archived rows are labelled as such in the paper.

---

## 6. Repository layout

```
asl/                        features, trackers, models, decoder and UI helpers
train_words.py, train.py     word / letter training
collect_words.py            record word clips
collect_test.py             capture a fixed word-test plan
import_videos.py            turn labelled videos into keypoint clips
evaluate_words.py           replay held-out word recordings
reproduce_main_results.py   rerun the main word-results table
compare_word_tests.py       compare two word replays
compare_studies.py          compare two simulation runs
decoder_study.py            reconstructed fixed-seed simulation
paper_updates.py            build result text from measured outputs
demo_words.py, demo_sentences.py   live word / sentence demos
data_test/                  63 word-test clips and manifest
models/                     MediaPipe assets and the 21-sign word TCN
results/                    replay evidence, decoder study, main table, historical logs
paper/                      main/supplementary PDFs and LaTeX
submission/                 LMS README template and ZIP builder
licenses/                   ASLNow MIT copyright/permission notice
THIRD-PARTY-NOTICES.txt      attribution, licence sources and provenance limits
RESULTS-STATUS.txt          what is and is not reproducible
tests/                      unit tests
How2Sign Training/asl_project/   combined demo, letter training and How2Sign baseline
```

## 7. Known limitations

One test signer ID with three clips per sign, not verified as physically independent of the training signers;
known-boundary replay rather than live camera-to-text; MediaPipe time excluded from the CPU timings. See Section 7
of the paper. Successful combined live operation on the presentation laptop remains unverified.

## 8. Credits and licences

Code written for a university course. Datasets and models keep their own licences: ASL Citizen (MSR,
non-commercial), WLASL (C-UDA, academic), How2Sign (CC BY-NC 4.0), MediaPipe (Apache 2.0), and the published ASLNow dataset (MIT).
Retain [THIRD-PARTY-NOTICES.txt](THIRD-PARTY-NOTICES.txt) and `licenses/ASLNow-MIT.txt` with redistribution. Obtain permission
before sharing anyone's landmark recordings.
