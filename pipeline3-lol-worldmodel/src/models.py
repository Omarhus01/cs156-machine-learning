"""Models and training loops: direct models, linear world model, tower hazard, Transformer world model."""
import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

import data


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

    def forward(self, x, extra=None):
        T = x.shape[1]
        h = self.embed(x) + self.minute(torch.arange(T, device=x.device))
        if extra is not None:
            h = h + extra[:, None, :]  # the same vector added to every minute's token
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


class Groups:
    """Which features use which output distribution in the world model."""

    def __init__(self, features):
        def idx(cond):
            return np.array([i for i, f in enumerate(features) if cond(f)], dtype=int)

        self.gain = idx(lambda f: f.endswith(("_totalGold", "_xp", "_minionsKilled", "_jungleMinionsKilled")))
        self.count = idx(lambda f: f.endswith(("_level", "_kills", "_deaths", "_assists", "_DRAGON", "_HORDE", "_plates")))
        self.pos = idx(lambda f: "position" in f)
        self.fall = np.array([features.index(f"{t}_down") for t in data.FALLABLE], dtype=int)
        self.prereq = np.array([features.index(f"{data.prerequisite(t)}_down") if data.prerequisite(t) else -1
                                for t in data.FALLABLE], dtype=int)


def world_targets(R, S, g):
    """Targets for predicting minute t+1 from minutes 0..t, t = 0..14.
    R raw and S scaled states (games, 16, features) -> arrays of shape (games, 15, ...)."""
    now, nxt = R[:, :-1], R[:, 1:]
    gain = np.log1p(np.clip(nxt[..., g.gain] - now[..., g.gain], 0, None))
    count = np.clip(nxt[..., g.count] - now[..., g.count], 0, None)
    pos = S[:, 1:, g.pos]
    pre_down = np.where(g.prereq >= 0, now[..., g.prereq], 1)
    can_fall = (now[..., g.fall] == 0) & (pre_down == 1)
    fell = nxt[..., g.fall] - now[..., g.fall]
    out = dict(gain=gain, count=count, pos=pos, fell=fell, can_fall=can_fall)
    return {k: v.astype("float32") for k, v in out.items()}


class WorldTransformer(nn.Module):
    """MinuteEncoder over minutes 0..t; the minute-t token -> the distribution of minute t+1."""

    def __init__(self, n_features, g, d=64, n_tiers=0):
        super().__init__()
        self.encoder = MinuteEncoder(n_features, d=d)
        self.gain = nn.Linear(d, 2 * len(g.gain))   # mean and log variance of log(1 + gain)
        self.count = nn.Linear(d, len(g.count))     # log rate of a Poisson count
        self.pos = nn.Linear(d, 2 * len(g.pos))     # mean and log variance of the scaled position
        self.fall = nn.Linear(d, len(g.fall))       # logit of a tower falling this minute
        self.tier = nn.Embedding(n_tiers, d) if n_tiers else None  # rank input (0 = no rank)

    def forward(self, x, tier=None):
        extra = self.tier(tier) if self.tier is not None and tier is not None else None
        h = self.encoder(x, extra)
        gm, gv = self.gain(h).chunk(2, dim=-1)
        pm, pv = self.pos(h).chunk(2, dim=-1)
        return dict(gain_mu=gm, gain_logvar=gv.clamp(-6, 6), count_lograte=self.count(h),
                    pos_mu=pm, pos_logvar=pv.clamp(-6, 6), fall_logit=self.fall(h))

    def loss(self, x, y, tier=None):
        """Sum of the four negative log-likelihoods, each averaged over its entries."""
        o = self(x, tier)

        def gauss_nll(mu, logvar, target):
            return 0.5 * (logvar + (target - mu) ** 2 / logvar.exp()).mean()

        l_gain = gauss_nll(o["gain_mu"], o["gain_logvar"], y["gain"])
        l_count = nn.functional.poisson_nll_loss(o["count_lograte"], y["count"], log_input=True)
        l_pos = gauss_nll(o["pos_mu"], o["pos_logvar"], y["pos"])
        bce = nn.functional.binary_cross_entropy_with_logits(o["fall_logit"], y["fell"], reduction="none")
        l_fall = (bce * y["can_fall"]).sum() / y["can_fall"].sum().clamp(min=1)
        parts = dict(gain=l_gain.item(), count=l_count.item(), pos=l_pos.item(), fall=l_fall.item())
        return l_gain + l_count + l_pos + l_fall, parts


def train_world(model, train, val, epochs=40, lr=1e-3, batch=128, patience=4, seed=156):
    """train/val: (x, y), x = scaled minutes 0..14 (games, 15, features), y = world_targets(...).
    Early stopping on validation loss; keeps the best weights."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    def to_t(a):
        return torch.tensor(a, dtype=torch.float32)

    xtr, ytr = to_t(train[0]), {k: to_t(v) for k, v in train[1].items()}
    xva, yva = to_t(val[0]), {k: to_t(v) for k, v in val[1].items()}
    tr_tier = torch.as_tensor(train[2]).long() if len(train) > 2 else None
    va_tier = torch.as_tensor(val[2]).long() if len(val) > 2 else None
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    best, best_state, wait, history = np.inf, None, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(xtr), generator=gen)
        for i in range(0, len(xtr), batch):
            idx = order[i:i + batch]
            opt.zero_grad()
            loss, _ = model.loss(xtr[idx], {k: v[idx] for k, v in ytr.items()},
                                 None if tr_tier is None else tr_tier[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss, parts = model.loss(xva, yva, va_tier)
        row = dict(epoch=epoch, val_loss=val_loss.item(), **{f"val_{k}": v for k, v in parts.items()})
        history.append(row)
        print({k: round(v, 4) for k, v in row.items()})
        if val_loss.item() < best - 1e-4:
            best, best_state, wait = val_loss.item(), copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    return pd.DataFrame(history)


class TransformerWorld:
    """Rollout wrapper: draws the next minute from the Transformer world model's distributions."""

    def __init__(self, model, g, mean, std, cont):
        self.model, self.g, self.mean, self.std = model, g, mean, std
        where = {f: i for i, f in enumerate(cont)}  # position of each feature inside the continuous block
        self.gain_c = np.array([where[i] for i in g.gain])
        self.count_c = np.array([where[i] for i in g.count])
        self.pos_c = np.array([where[i] for i in g.pos])
        self.n_cont = len(cont)

    def sample(self, S, R, t, rng, ctx=None):
        self.model.eval()
        tier = None if ctx is None else torch.as_tensor(ctx).long()
        with torch.no_grad():
            o = self.model(torch.tensor(S[:, :t + 1], dtype=torch.float32), tier)
        o = {k: v[:, -1].double().numpy() for k, v in o.items()}  # the minute-t token
        now = R[:, t]
        out = np.empty((len(S), self.n_cont))

        noise = rng.standard_normal(o["gain_mu"].shape)
        gain = np.expm1(o["gain_mu"] + np.exp(0.5 * o["gain_logvar"]) * noise)
        out[:, self.gain_c] = now[:, self.g.gain] + np.clip(gain, 0, None)

        out[:, self.count_c] = now[:, self.g.count] + rng.poisson(np.exp(o["count_lograte"]))

        noise = rng.standard_normal(o["pos_mu"].shape)
        pos = o["pos_mu"] + np.exp(0.5 * o["pos_logvar"]) * noise
        out[:, self.pos_c] = pos * self.std[self.g.pos] + self.mean[self.g.pos]

        haz = 1 / (1 + np.exp(-o["fall_logit"]))
        return out, haz


def train_world_ss(model, R, S, y, g, mean, std, epochs=10, p_max=0.5, lr=5e-4, batch=128, seed=156):
    """Scheduled sampling: fine-tune a trained world model with some input minutes replaced by its own draws.
    The chance of replacing a minute rises linearly to p_max over the epochs. Tower states stay real."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)

    def to_t(a):
        return torch.tensor(a, dtype=torch.float32)

    r_all, x_all = to_t(R[:, :15]), to_t(S[:, :15])
    y_all = {k: to_t(v) for k, v in y.items()}
    gi, ci, pi = (torch.as_tensor(a) for a in (g.gain, g.count, g.pos))
    m, s = to_t(mean), to_t(std)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    history = []
    for epoch in range(1, epochs + 1):
        p = p_max * epoch / epochs
        model.train()
        total, n = 0.0, 0
        order = torch.randperm(len(x_all), generator=gen)
        for i in range(0, len(x_all), batch):
            idx = order[i:i + batch]
            x, r = x_all[idx], r_all[idx]
            with torch.no_grad():
                o = model(x)  # output at minute t -> distribution of minute t+1
                gain = r[..., gi] + torch.expm1(o["gain_mu"] + (0.5 * o["gain_logvar"]).exp()
                                                * torch.randn(o["gain_mu"].shape, generator=gen)).clamp(min=0)
                count = r[..., ci] + torch.poisson(o["count_lograte"].exp(), generator=gen)
                pos = o["pos_mu"] + (0.5 * o["pos_logvar"]).exp() * torch.randn(o["pos_mu"].shape, generator=gen)
                drawn = x[:, 1:].clone()  # minutes 1..14; tower states stay real
                drawn[..., gi] = ((gain - m[gi]) / s[gi])[:, :-1]
                drawn[..., ci] = ((count - m[ci]) / s[ci])[:, :-1]
                drawn[..., pi] = pos[:, :-1]
                swap = torch.rand(x.shape[0], x.shape[1] - 1, 1, generator=gen) < p
                x_mix = x.clone()
                x_mix[:, 1:] = torch.where(swap, drawn, x[:, 1:])
            opt.zero_grad()
            loss, _ = model.loss(x_mix, {k: v[idx] for k, v in y_all.items()})
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total, n = total + loss.item() * len(idx), n + len(idx)
        history.append(dict(epoch=epoch, p=round(p, 2), train_loss=total / n))
        print(history[-1])
    return pd.DataFrame(history)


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