# session_gru.py
from dataclasses import dataclass
from typing import Dict, List, Tuple
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

PAD_IDX = 0  # padding token

def build_item_mappings(items: pd.Series):
    uniq = np.unique(items.values)
    item2idx = {int(i): idx for idx, i in enumerate(uniq, start=1)}  # 1..N
    idx2item = {idx: int(i) for i, idx in item2idx.items()}
    return item2idx, idx2item

def make_user_sequences(df: pd.DataFrame, user_col="userId", item_col="movieId", time_col="timestamp"):
    df = df[[user_col, item_col, time_col]].sort_values([user_col, time_col])
    seqs = defaultdict(list)
    for u, g in df.groupby(user_col):
        seqs[int(u)] = g[item_col].astype(int).tolist()
    return seqs

class NextItemDataset(Dataset):
    def __init__(self, user_seqs: Dict[int, List[int]], item2idx: Dict[int,int], max_len: int = 50):
        self.max_len = max_len
        self.samples: List[Tuple[List[int], int]] = []
        for items in user_seqs.values():
            if len(items) < 2:
                continue
            for t in range(1, len(items)):
                hist = items[max(0, t - max_len):t]
                tgt  = items[t]
                hist_idx = [item2idx[i] for i in hist if i in item2idx]
                if not hist_idx or tgt not in item2idx:
                    continue
                self.samples.append((hist_idx, item2idx[tgt]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        hist_idx, tgt_idx = self.samples[idx]
        pad = self.max_len - len(hist_idx)
        if pad > 0:
            hist_idx = [PAD_IDX] * pad + hist_idx
        else:
            hist_idx = hist_idx[-self.max_len:]
        x = torch.tensor(hist_idx, dtype=torch.long)
        y = torch.tensor(tgt_idx, dtype=torch.long)
        return x, y

class GRU4Rec(nn.Module):
    def __init__(self, num_items: int, emb_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.emb = nn.Embedding(num_items + 1, emb_dim, padding_idx=PAD_IDX)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, num_items + 1)

    def forward(self, x):
        e = self.emb(x)            # [B,T,E]
        h, _ = self.gru(e)         # [B,T,H]
        h_last = h[:, -1, :]       # [B,H]
        return self.out(h_last)    # [B,V]

@dataclass
class GRUArtifacts:
    model: GRU4Rec
    item2idx: Dict[int,int]
    idx2item: Dict[int,int]
    user_hist_idx: Dict[int, List[int]]
    max_len: int

def train_gru_model(
    df_train: pd.DataFrame,
    user_col="userId", item_col="movieId", time_col="timestamp",
    max_len=50, emb_dim=64, hidden_dim=128,
    epochs=3, batch_size=256, lr=1e-3, device="cpu",
) -> GRUArtifacts:
    item2idx, idx2item = build_item_mappings(df_train[item_col])
    user_seqs = make_user_sequences(df_train, user_col, item_col, time_col)

    ds = NextItemDataset(user_seqs, item2idx, max_len=max_len)
    if len(ds) == 0:
        raise RuntimeError("Not enough sequential data to train GRU.")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = GRU4Rec(num_items=len(item2idx), emb_dim=emb_dim, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    model.train()
    for ep in range(1, epochs + 1):
        total, n = 0.0, 0
        for x, y in dl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            total += float(loss.item()) * x.size(0)
            n += x.size(0)
        print(f"[GRU] epoch {ep}/{epochs} loss={total/n:.4f}")

    user_hist_idx = {}
    for u, items in user_seqs.items():
        idx_seq = [item2idx[i] for i in items if i in item2idx][-max_len:]
        if len(idx_seq) < max_len:
            idx_seq = [PAD_IDX] * (max_len - len(idx_seq)) + idx_seq
        user_hist_idx[u] = idx_seq

    return GRUArtifacts(model, item2idx, idx2item, user_hist_idx, max_len)

@torch.no_grad()
def get_top_n_candidates(artifacts: GRUArtifacts, raw_user_id: int, seen_items_train: set, n: int = 100, device: str = "cpu"):
    model = artifacts.model.to(device).eval()
    if raw_user_id not in artifacts.user_hist_idx:
        return []
    x = torch.tensor([artifacts.user_hist_idx[raw_user_id]], dtype=torch.long, device=device)
    logits = model(x).squeeze(0)  # [V]
    scores = logits.clone()
    scores[PAD_IDX] = -1e9
    for it in seen_items_train:
        idx = artifacts.item2idx.get(int(it))
        if idx is not None:
            scores[idx] = -1e9
    topk = torch.topk(scores, k=min(n, scores.numel())).indices.tolist()
    out = []
    for idx in topk:
        if idx == PAD_IDX:
            continue
        it = artifacts.idx2item.get(idx)
        if it is not None:
            out.append((it, float(logits[idx].item())))
        if len(out) >= n:
            break
    return out
