"""Models and the training loop for the direct models."""
import copy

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