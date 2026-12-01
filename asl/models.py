"""Trained recognisers: SVM, Random Forest and MLP on window features, and a
small temporal convolutional network (TCN) on frame sequences."""
from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config

STATIC_MODELS = ("svm", "rf", "mlp")
ALL_MODELS = STATIC_MODELS + ("tcn",)


def make_static(name: str, seed: int = config.SEED):
    if name == "svm":
        # calibrated RBF SVM (Platt scaling) -> letter probabilities for the decoder
        return make_pipeline(StandardScaler(),
                             CalibratedClassifierCV(SVC(kernel="rbf", C=10.0, gamma="scale",
                                                        random_state=seed),
                                                    method="sigmoid", cv=3, ensemble=False))
    if name == "rf":
        return RandomForestClassifier(n_estimators=300, min_samples_leaf=1, n_jobs=-1,
                                      random_state=seed)
    if name == "mlp":
        return make_pipeline(StandardScaler(),
                             MLPClassifier(hidden_layer_sizes=(256, 128), alpha=1e-3,
                                           early_stopping=True, max_iter=300,
                                           random_state=seed))
    raise ValueError(name)


# ---------------------------------------------------------------- TCN (PyTorch)
def _torch():
    import torch
    import torch.nn as nn
    return torch, nn


def build_tcn(in_dim: int, n_classes: int, width: int = 128, dropout: float = 0.2):
    torch, nn = _torch()

    class Block(nn.Module):
        def __init__(self, c, dilation):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation), nn.BatchNorm1d(c),
                nn.ReLU(), nn.Dropout(dropout),
                nn.Conv1d(c, c, 3, padding=dilation, dilation=dilation), nn.BatchNorm1d(c))
            self.act = nn.ReLU()

        def forward(self, x):
            return self.act(x + self.net(x))

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Sequential(nn.Conv1d(in_dim, width, 1), nn.BatchNorm1d(width), nn.ReLU())
            self.blocks = nn.Sequential(Block(width, 1), Block(width, 2), Block(width, 4))
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * width, n_classes))

        def forward(self, x):                    # x: (B, T, D)
            h = self.blocks(self.inp(x.transpose(1, 2)))
            h = torch.cat([h.mean(-1), h.amax(-1)], dim=1)
            return self.head(h)

    return TCN()


class TCNClassifier:
    """sklearn-like wrapper so the TCN can be trained, saved and used like the others."""

    def __init__(self, epochs=20, lr=2e-3, batch=128, seed=config.SEED, device="cpu"):
        self.epochs, self.lr, self.batch, self.seed, self.device = epochs, lr, batch, seed, device
        self.model = None
        self.mean = self.std = None
        self.classes_ = None
        self.history = []

    def _prep(self, X):
        return (X - self.mean) / self.std

    def fit(self, X, y, X_val=None, y_val=None, n_classes=None, verbose=True):
        torch, nn = _torch()
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.classes_ = np.arange(n_classes or int(y.max()) + 1)
        flat = X.reshape(-1, X.shape[-1])
        self.mean = flat.mean(0, keepdims=True).astype(np.float32)
        self.std = (flat.std(0, keepdims=True) + 1e-6).astype(np.float32)
        self.model = build_tcn(X.shape[-1], len(self.classes_)).to(self.device)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)
        lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
        Xt = torch.tensor(self._prep(X)); yt = torch.tensor(y, dtype=torch.long)
        best, best_state = -1.0, None
        for ep in range(self.epochs):
            self.model.train()
            perm = rng.permutation(len(Xt))
            tot = 0.0
            for i in range(0, len(perm), self.batch):
                b = perm[i:i + self.batch]
                opt.zero_grad()
                loss = lossf(self.model(Xt[b].to(self.device)), yt[b].to(self.device))
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            sched.step()
            msg = f"  TCN epoch {ep + 1:2d}/{self.epochs} loss {tot / len(perm):.3f}"
            if X_val is not None and len(X_val):
                acc = float((self.predict(X_val) == y_val).mean())
                msg += f"  val acc {acc:.3f}"
                if acc >= best:
                    best = acc
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            self.history.append(msg)
            if verbose:
                print(msg)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, X):
        torch, _ = _torch()
        self.model.eval()
        with torch.no_grad():
            out = []
            for i in range(0, len(X), 512):
                xb = torch.tensor(self._prep(X[i:i + 512]))
                out.append(torch.softmax(self.model(xb.to(self.device)), 1).cpu().numpy())
        return np.concatenate(out)

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def n_params(self):
        return sum(p.numel() for p in self.model.parameters())

    def save(self, path):
        torch, _ = _torch()
        torch.save({"state": self.model.state_dict(), "mean": self.mean, "std": self.std,
                    "in_dim": self.mean.shape[-1], "n_classes": len(self.classes_)}, path)

    @classmethod
    def load(cls, path):
        torch, _ = _torch()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls()
        obj.model = build_tcn(ck["in_dim"], ck["n_classes"])
        obj.model.load_state_dict(ck["state"])
        obj.model.eval()
        obj.mean, obj.std = ck["mean"], ck["std"]
        obj.classes_ = np.arange(ck["n_classes"])
        return obj


def n_params_static(model) -> int:
    """Rough parameter count for the sklearn models (for the model-size table)."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if isinstance(est, CalibratedClassifierCV):
        cc = est.calibrated_classifiers_[0]
        est = getattr(cc, "estimator", None) or getattr(cc, "base_estimator", None)
    if isinstance(est, SVC):
        return int(est.support_vectors_.size + est.dual_coef_.size + est.intercept_.size)
    if isinstance(est, RandomForestClassifier):
        return int(sum(t.tree_.node_count for t in est.estimators_))
    if isinstance(est, MLPClassifier):
        return int(sum(w.size for w in est.coefs_) + sum(b.size for b in est.intercepts_))
    return 0
