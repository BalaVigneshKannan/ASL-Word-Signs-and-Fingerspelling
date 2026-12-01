"""
Train the TCN that reads the words of a signed sentence (CTC loss).

How2Sign only:
    python scripts/train_words.py --train data/how2sign_train.npz --val data/how2sign_val.npz

How2Sign + your own recordings (recommended for the live demo):
    python scripts/train_words.py --train data/how2sign_train.npz --val data/how2sign_val.npz \
                                  --own data/words_own

Only your own recordings (fast, small vocabulary):
    python scripts/train_words.py --own data/words_own

Writes models/words_tcn.pt, reports/words_training.png, reports/words_results.txt
and, when single-word clips exist, reports/words_cm.png.
"""
import argparse
import glob
import os
import random
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.features import sequence_features, SEQ_DIM  # noqa: E402
from src.how2sign import tokenize  # noqa: E402
from src.models import TCN, Vocab, greedy_ctc, save_tcn  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")


# ------------------------------------------------------------------ data
def load_npz(path):
    d = np.load(path, allow_pickle=True)
    return [(s.astype(np.float32), tokenize(t)) for s, t in zip(d["seqs"], d["sents"])]


def load_own(folder, stride):
    items = []
    for f in sorted(glob.glob(os.path.join(folder, "*", "*.npy"))):
        label = os.path.basename(os.path.dirname(f)).replace("_", " ")
        items.append((np.load(f)[::stride].astype(np.float32), tokenize(label)))
    return items


def augment(seq, rng):
    s = seq.copy()
    T = len(s)
    speed = rng.uniform(0.8, 1.25)                                   # signing speed
    idx = np.clip(np.round(np.arange(0, T, speed)).astype(int), 0, T - 1)
    s = s[idx]
    xy = s[..., :2]
    centre = xy.reshape(-1, 2).mean(0)
    th = rng.uniform(-0.15, 0.15)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], np.float32)
    s[..., :2] = (xy - centre) @ R.T * rng.uniform(0.9, 1.1) + centre + rng.normal(0, 3, 2)
    drop = rng.random(len(s)) < 0.05                                 # simulate tracking dropouts
    s[drop, 8:, 2] = 0
    return s


class SignDataset(Dataset):
    def __init__(self, items, vocab, mean, std, train):
        self.items, self.vocab, self.mean, self.std, self.train = items, vocab, mean, std, train
        self.rng = np.random.default_rng()

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        seq, toks = self.items[i]
        if self.train:
            seq = augment(seq, self.rng)
        x = (sequence_features(seq) - self.mean) / self.std
        return torch.from_numpy(x), torch.tensor(self.vocab.encode(toks), dtype=torch.long)


def collate(batch):
    xs, ys = zip(*batch)
    xl = torch.tensor([len(x) for x in xs])
    yl = torch.tensor([len(y) for y in ys])
    X = nn.utils.rnn.pad_sequence(xs, batch_first=True)
    return X, xl, torch.cat(ys), yl


def edit_distance(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = d[j]
            d[j] = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return d[-1]


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="*", default=[], help="prepared How2Sign .npz file(s)")
    ap.add_argument("--val", nargs="*", default=[], help="prepared How2Sign val .npz file(s)")
    ap.add_argument("--own", default=None, help="folder from collect.py words")
    ap.add_argument("--own-stride", type=int, default=2, help="webcam is ~30 fps; 2 matches prepared How2Sign")
    ap.add_argument("--own-repeat", type=int, default=5, help="oversample your own clips")
    ap.add_argument("--vocab-size", type=int, default=2000)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--channels", type=int, default=256)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(ROOT, "models", "words_tcn.pt"))
    a = ap.parse_args()

    random.seed(0), np.random.seed(0), torch.manual_seed(0)
    train = [it for p in a.train for it in load_npz(p)]
    val = [it for p in a.val for it in load_npz(p)]
    own = load_own(a.own, a.own_stride) if a.own else []
    if own:                                    # 80/20 split of own clips, per label
        by = {}
        for it in own:
            by.setdefault(" ".join(it[1]), []).append(it)
        for lst in by.values():
            random.shuffle(lst)
            k = max(1, len(lst) // 5) if len(lst) >= 3 else 0
            val += lst[:k]
            train += lst[k:] * a.own_repeat
    if not train:
        sys.exit("No training data. Give --train and/or --own.")
    if not val:
        random.shuffle(train)
        k = max(1, len(train) // 10)
        val, train = train[:k], train[k:]

    counts = Counter(w for _, t in train for w in t)
    own_words = {w for _, t in own for w in t}
    words = sorted(own_words) + [w for w, _ in counts.most_common() if w not in own_words]
    vocab = Vocab(words[: max(a.vocab_size, len(own_words))])
    cov = sum(c for w, c in counts.items() if w in vocab.stoi) / max(1, sum(counts.values()))
    print(f"train {len(train)}  val {len(val)}  vocab {len(vocab)} (covers {cov:.1%} of training words)")

    # feature normalisation from a sample of training clips
    sample = np.concatenate([sequence_features(s) for s, _ in random.sample(train, min(500, len(train)))])
    mean, std = sample.mean(0), sample.std(0) + 1e-5

    # CTC needs at least as many frames as words
    train = [it for it in train if len(it[0]) >= 2 * len(it[1]) and it[1]]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dl_tr = DataLoader(SignDataset(train, vocab, mean, std, True), batch_size=a.batch, shuffle=True,
                       collate_fn=collate, num_workers=a.workers)
    dl_va = DataLoader(SignDataset(val, vocab, mean, std, False), batch_size=a.batch, collate_fn=collate,
                       num_workers=a.workers)

    model = TCN(SEQ_DIM, len(vocab), ch=a.channels).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl_tr))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    print(f"Training on {dev}, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")

    hist, best = {"train": [], "val": [], "wer": []}, 9e9
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    for ep in range(1, a.epochs + 1):
        model.train()
        tl = 0
        for X, xl, Y, yl in dl_tr:
            lp = model(X.to(dev)).transpose(0, 1)                      # (T,B,V)
            loss = ctc(lp, Y.to(dev), xl.to(dev), yl.to(dev))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tl += loss.item()
        vl, errs, nref, examples, singles = evaluate(model, dl_va, ctc, vocab, dev)
        wer = errs / max(1, nref)
        hist["train"].append(tl / len(dl_tr)), hist["val"].append(vl), hist["wer"].append(wer)
        print(f"epoch {ep:3d}  train loss {hist['train'][-1]:.3f}  val loss {vl:.3f}  WER {wer:.1%}")
        if wer < best:
            best = wer
            save_tcn(model, vocab, mean, std, a.out)
            best_examples, best_singles = examples, singles

    # ---- reports
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["train"], label="train"), ax[0].plot(hist["val"], label="val")
    ax[0].set_title("CTC loss"), ax[0].set_xlabel("epoch"), ax[0].legend()
    ax[1].plot([w * 100 for w in hist["wer"]]), ax[1].set_title("Validation word error rate (%)")
    ax[1].set_xlabel("epoch")
    fig.tight_layout(), fig.savefig(os.path.join(ROOT, "reports", "words_training.png"), dpi=120)

    with open(os.path.join(ROOT, "reports", "words_results.txt"), "w") as fh:
        fh.write(f"Best validation WER: {best:.4f}\nVocabulary: {len(vocab)} words\n\n")
        for ref, hyp in best_examples[:40]:
            fh.write(f"REF: {ref}\nHYP: {hyp}\n\n")

    if best_singles:
        from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score
        ref, hyp = zip(*best_singles)
        top = [w for w, _ in Counter(ref).most_common(30)]
        pairs = [(r, h if h in top else "(other)") for r, h in best_singles if r in top]
        if pairs:
            r, h = zip(*pairs)
            fig, ax = plt.subplots(figsize=(11, 10))
            ConfusionMatrixDisplay.from_predictions(r, h, labels=top + ["(other)"], ax=ax, colorbar=False,
                                                    cmap="Blues", xticks_rotation=90)
            ax.set_title(f"Single-word clips (accuracy {accuracy_score(ref, hyp):.1%})")
            fig.tight_layout(), fig.savefig(os.path.join(ROOT, "reports", "words_cm.png"), dpi=120)
    print(f"Best WER {best:.1%} -> {a.out}")


@torch.no_grad()
def evaluate(model, dl, ctc, vocab, dev):
    model.eval()
    vl, errs, nref, examples, singles = 0, 0, 0, [], []
    for X, xl, Y, yl in dl:
        lp = model(X.to(dev))
        vl += ctc(lp.transpose(0, 1), Y.to(dev), xl.to(dev), yl.to(dev)).item()
        targets = torch.split(Y, yl.tolist())
        for b in range(len(X)):
            hyp = vocab.decode(greedy_ctc(lp[b].cpu(), int(xl[b])))
            ref = vocab.decode(targets[b].tolist())
            errs += edit_distance(ref, hyp)
            nref += len(ref)
            examples.append((" ".join(ref), " ".join(hyp)))
            if len(ref) == 1:
                singles.append((ref[0], " ".join(hyp) or "(nothing)"))
    return vl / max(1, len(dl)), errs, nref, examples, singles


if __name__ == "__main__":
    main()
