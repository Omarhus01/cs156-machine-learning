"""Models and the training loop for the direct models."""
import copy
import data 

import numpy as np
import pandas as pd
import torch
from torch import nn



class LSTMDirect(nn.Module):
    """Reads minutes 0..5 in order; the memory after minute 5 -> 6 tower logits."""

    def __init__(self, n_features, hidden=64, n_out=6):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, batch_first=True)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.head(h[-1])

class MinuteEncoder(nn.Module):
    """One token per minute + minute embedding, causal Transformer: minute t sees only minutes 0..t."""

    def __init__(self, n_features, d=64, heads=4, layers=2, max_minutes=16, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(n_features, d)
        self.minute = nn.Embedding(max_minutes, d)
        layer = nn.TransformerEncoderLayer(d, heads, dim_feedforward=2 * d, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def forward(self, x):
        T = x.shape[1]
        h = self.embed(x) + self.minute(torch.arange(T, device=x.device))
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        return self.encoder(h, mask=mask, is_causal=True)


class TransformerDirect(nn.Module):
    """MinuteEncoder over minutes 0..5; the minute-5 token -> 6 tower logits."""

    def __init__(self, n_features, d=64, n_out=6):
        super().__init__()
        self.encoder = MinuteEncoder(n_features, d=d)
        self.head = nn.Linear(d, n_out)

    def forward(self, x):
        return self.head(self.encoder(x)[:, -1])

class LinearWorldModel:
    """VAR(p) for the continuous part of the state, fit by ridge least squares on scaled states."""

    def __init__(self, lags=2, ridge=1.0):
        self.lags, self.ridge = lags, ridge

    def _rows(self, S, t):
        """Design rows for predicting minute t+1 from minutes t, t-1, ..., t-lags+1, plus a constant."""
        parts = [S[:, t - k] for k in range(self.lags)]
        return np.concatenate(parts + [np.ones((len(S), 1))], axis=1)

    def fit(self, S, cont):
        """S: scaled states (games, 16, features); cont: indices of the continuous features."""
        self.cont = np.asarray(cont)
        ts = range(self.lags - 1, S.shape[1] - 1)
        X = np.concatenate([self._rows(S, t) for t in ts])
        Y = np.concatenate([S[:, t + 1, self.cont] for t in ts])
        self.W = np.linalg.solve(X.T @ X + self.ridge * np.eye(X.shape[1]), X.T @ Y)
        self.sigma = (Y - X @ self.W).std(axis=0)
        return self

    def predict_next(self, S, t):
        """Mean of the continuous features at minute t+1, given minutes up to t."""
        return self._rows(S, t) @ self.W

def fit_logistic(X, y, l2=1.0, steps=200):
    """Logistic regression by L-BFGS; same objective as scikit-learn's LogisticRegression with C = 1 / l2."""
    X = torch.tensor(X, dtype=torch.float64)
    y = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(X.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = (nn.functional.binary_cross_entropy_with_logits(X @ w + b, y, reduction="sum")
                + 0.5 * l2 * (w @ w)) / len(y)
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), b.item()


def logistic_proba(X, wb):
    w, b = wb
    return 1 / (1 + np.exp(-(X @ w + b)))

class TowerHazard:
    """One logistic regression per tower: chance it falls in the next minute, given it is standing,
    the tower before it in its lane is down, and the scaled state now."""

    def fit(self, S, R, features, towers):
        """S: scaled states, R: raw states, both (games, 16, features)."""
        self.towers = towers
        self.idx = {f: i for i, f in enumerate(features)}
        self.models = {}
        for tw in towers:
            X, y = self._rows(S, R, tw)
            self.models[tw] = fit_logistic(X, y)
        return self

    def _can_fall(self, R_t, tw):
        """True where the tower is standing and its prerequisite is down. R_t: (games, features)."""
        ok = R_t[:, self.idx[f"{tw}_down"]] == 0
        pre = data.prerequisite(tw)
        if pre:
            ok &= R_t[:, self.idx[f"{pre}_down"]] == 1
        return ok

    def _rows(self, S, R, tw):
        X, y = [], []
        for t in range(S.shape[1] - 1):
            ok = self._can_fall(R[:, t], tw)
            X.append(S[ok, t])
            y.append(R[ok, t + 1, self.idx[f"{tw}_down"]])
        return np.concatenate(X), np.concatenate(y)

    def predict(self, S_t, R_t):
        """Chance each tower falls in the next minute (0 where it cannot fall): (games, towers)."""
        out = np.zeros((len(S_t), len(self.towers)))
        for j, tw in enumerate(self.towers):
            ok = self._can_fall(R_t, tw)
            if ok.any():
                out[ok, j] = logistic_proba(S_t[ok], self.models[tw])
        return out


class VARWorld:
    """VAR for the continuous features + tower hazard: the step() a rollout needs."""

    def __init__(self, var, haz):
        self.var, self.haz = var, haz

    def step(self, S, R, t):
        mu = self.var.predict_next(S, t)
        sigma = np.broadcast_to(self.var.sigma, mu.shape)
        return mu, sigma, self.haz.predict(S[:, t], R[:, t])
    

def train_direct(model, train, val, epochs=60, lr=1e-3, batch=256, patience=5, seed=156):
    """Mini-batch training with early stopping on validation loss; keeps the best weights."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    Xtr, ytr = (torch.tensor(a) for a in train)
    Xva, yva = (torch.tensor(a) for a in val)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    loss_fn = nn.BCEWithLogitsLoss()

    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            train_loss = loss_fn(model(Xtr), ytr).item()
            val_loss = loss_fn(model(Xva), yva).item()
        history.append((epoch, train_loss, val_loss))
        if val_loss < best - 1e-4:
            best, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return pd.DataFrame(history, columns=["epoch", "train_loss", "val_loss"])


def predict(model, X):
    """Chances (0 to 1) for each tower."""
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X))).numpy()