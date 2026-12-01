"""TCN (Temporal Convolutional Network) with a CTC head for sign -> words."""
import json

import torch
import torch.nn as nn

BLANK, UNK = "<blank>", "<unk>"


class Vocab:
    def __init__(self, words):
        self.itos = [BLANK, UNK] + [w for w in words if w not in (BLANK, UNK)]
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def encode(self, tokens):
        return [self.stoi.get(t, 1) for t in tokens]

    def decode(self, ids):
        return [self.itos[i] for i in ids]

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        with open(path, "w") as fh:
            json.dump(self.itos, fh)

    @classmethod
    def load(cls, path):
        with open(path) as fh:
            itos = json.load(fh)
        v = cls([])
        v.itos, v.stoi = itos, {w: i for i, w in enumerate(itos)}
        return v


class TemporalBlock(nn.Module):
    def __init__(self, ch, dilation, k=3, p=0.2):
        super().__init__()
        pad = (k - 1) * dilation // 2                     # 'same' length, sees both sides
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation), nn.BatchNorm1d(ch), nn.ReLU(), nn.Dropout(p),
            nn.Conv1d(ch, ch, k, padding=pad, dilation=dilation), nn.BatchNorm1d(ch), nn.ReLU(), nn.Dropout(p))

    def forward(self, x):
        return torch.relu(x + self.net(x))


class TCN(nn.Module):
    """Input (B, T, D) -> log-probs (B, T, V) for CTC."""

    def __init__(self, in_dim, n_classes, ch=256, dilations=(1, 2, 4, 8, 16), dropout=0.2):
        super().__init__()
        self.cfg = dict(in_dim=in_dim, n_classes=n_classes, ch=ch, dilations=list(dilations), dropout=dropout)
        self.inp = nn.Sequential(nn.Conv1d(in_dim, ch, 1), nn.BatchNorm1d(ch), nn.ReLU())
        self.blocks = nn.Sequential(*[TemporalBlock(ch, d, p=dropout) for d in dilations])
        self.out = nn.Conv1d(ch, n_classes, 1)

    def forward(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))
        return self.out(h).transpose(1, 2).log_softmax(-1)


def greedy_ctc(log_probs, length=None):
    """(T, V) -> list of class ids (merge repeats, drop blanks)."""
    ids = log_probs[: length or log_probs.shape[0]].argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and i != 0:
            out.append(i)
        prev = i
    return out


def save_tcn(model, vocab, mean, std, path):
    torch.save({"cfg": model.cfg, "state": model.state_dict(), "vocab": vocab.itos,
                "mean": mean, "std": std}, path)


def load_tcn(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = TCN(**ck["cfg"]).to(device)
    m.load_state_dict(ck["state"])
    m.eval()
    v = Vocab([])
    v.itos, v.stoi = ck["vocab"], {w: i for i, w in enumerate(ck["vocab"])}
    return m, v, ck["mean"], ck["std"]
