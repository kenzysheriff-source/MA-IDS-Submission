"""Graph Attention Network encoder for the Lateral Movement agent (Eq. 3.9-3.10).

Each segment embeds its own part of the training-period authentication graph
(hosts as nodes, source->destination logins as edges) with a two-layer GAT
(Velickovic et al., 2018), trained self-supervised by link prediction. The
host embedding is appended to the Lateral Movement agent's per-host-hour
features, so its A3C/A2C policy (Eq. 3.11) acts on graph-aware input.

The layer is written directly from Eq. 3.9-3.10 in plain PyTorch, so it needs
no extra dependency; it computes what torch_geometric's GATConv computes:

    e_ij     = LeakyReLU(a^T [W h_i || W h_j])
    alpha_ij = softmax_j(e_ij) over the neighbourhood N_i (incl. i itself)
    h_i'     = sigma( sum_j alpha_ij W h_j )

Privacy: each segment trains on edges whose source host is in that segment
and keeps its embeddings; nothing about the graph is shared.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch import nn


class GATLayer(nn.Module):
    def __init__(self, d_in: int, d_out: int, heads: int = 2, concat: bool = True):
        super().__init__()
        self.heads, self.d_out, self.concat = heads, d_out, concat
        self.W = nn.Linear(d_in, heads * d_out, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, d_out))
        self.a_dst = nn.Parameter(torch.empty(heads, d_out))
        nn.init.xavier_uniform_(self.W.weight)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)
        self.leaky = nn.LeakyReLU(0.2)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = h.shape[0]
        src, dst = edge_index                         # message j=src -> i=dst
        wh = self.W(h).view(n, self.heads, self.d_out)
        e = self.leaky((wh[dst] * self.a_dst).sum(-1) + (wh[src] * self.a_src).sum(-1))
        e_max = torch.full((n, self.heads), -1e30, dtype=e.dtype)
        e_max = e_max.scatter_reduce(0, dst.unsqueeze(1).expand_as(e), e, reduce="amax")
        ex = torch.exp(e - e_max[dst])
        den = torch.zeros(n, self.heads, dtype=e.dtype).index_add_(0, dst, ex)
        alpha = ex / den[dst].clamp_min(1e-16)        # Eq. 3.9
        out = torch.zeros(n, self.heads, self.d_out, dtype=e.dtype)
        out.index_add_(0, dst, alpha.unsqueeze(-1) * wh[src])   # Eq. 3.10 (before sigma)
        return out.reshape(n, -1) if self.concat else out.mean(1)


class GATEncoder(nn.Module):
    def __init__(self, d_in: int, hidden: int = 16, d_out: int = 8, heads: int = 2):
        super().__init__()
        self.l1 = GATLayer(d_in, hidden, heads, concat=True)
        self.l2 = GATLayer(hidden * heads, d_out, 1, concat=False)
        self.act = nn.ELU()

    def forward(self, x, edge_index):
        return self.l2(self.act(self.l1(x, edge_index)), edge_index)


def _node_features(n: int, src: np.ndarray, dst: np.ndarray, w: np.ndarray,
                   member: np.ndarray) -> np.ndarray:
    f = np.zeros((n, 5))
    np.add.at(f[:, 0], src, 1)
    np.add.at(f[:, 1], dst, 1)
    np.add.at(f[:, 2], src, w)
    np.add.at(f[:, 3], dst, w)
    f[:, :4] = np.log1p(f[:, :4])
    f[:, 4] = member
    sd = f.std(0)
    return ((f - f.mean(0)) / np.where(sd > 0, sd, 1)).astype(np.float32)


def train_segment_gat(src: np.ndarray, dst: np.ndarray, weight: np.ndarray, member: np.ndarray,
                      seed: int, epochs: int = 100, d_out: int = 8, lr: float = 0.01,
                      max_edges: int = 400_000) -> tuple[np.ndarray, dict]:
    """Local node ids 0..n-1. Returns (embeddings n x d_out, info)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = int(max(src.max(), dst.max())) + 1
    x = torch.as_tensor(_node_features(n, src, dst, weight, member))
    if len(src) > max_edges:                       # keep the heaviest edges
        keep = np.argsort(-weight, kind="stable")[:max_edges]
        src, dst = src[keep], dst[keep]
    und_s = np.concatenate([src, dst, np.arange(n)])
    und_d = np.concatenate([dst, src, np.arange(n)])          # undirected + self-loops
    ei = torch.as_tensor(np.stack([und_s, und_d]), dtype=torch.long)
    pos = torch.as_tensor(np.stack([src, dst]), dtype=torch.long)
    model = GATEncoder(x.shape[1], d_out=d_out)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    bce = nn.BCEWithLogitsLoss()
    losses = []
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        z = model(x, ei)
        neg = torch.as_tensor(rng.integers(0, n, size=(2, pos.shape[1])), dtype=torch.long)
        lp = (z[pos[0]] * z[pos[1]]).sum(-1)
        ln = (z[neg[0]] * z[neg[1]]).sum(-1)
        loss = bce(torch.cat([lp, ln]), torch.cat([torch.ones_like(lp), torch.zeros_like(ln)]))
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        z = model(x, ei).numpy()
        lp = (z[src] * z[dst]).sum(-1)
        nn_ = rng.integers(0, n, size=(2, len(src)))
        ln = (z[nn_[0]] * z[nn_[1]]).sum(-1)
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score(np.r_[np.ones(len(lp)), np.zeros(len(ln))], np.r_[lp, ln]))
    return z, {"nodes": n, "edges": int(len(src)), "epochs": epochs,
               "final_loss": round(losses[-1], 5), "link_auc_train": round(auc, 4)}


def segment_embeddings(edges: pd.DataFrame, host_code: dict, host_seg: np.ndarray, seed: int,
                       epochs: int = 100, d_out: int = 8) -> tuple[np.ndarray, np.ndarray, dict]:
    """edges: train_host_edges (source, destination, count) with host names.

    Returns emb[n_hosts, d_out] (standardised; zeros where unknown), has[n_hosts]
    (1 if the host got an embedding from its own segment's GAT) and info.
    """
    s = edges["source"].map(host_code)
    d = edges["destination"].map(host_code)
    ok = s.notna() & d.notna()
    s, d = s[ok].to_numpy(np.int64), d[ok].to_numpy(np.int64)
    w = edges.loc[ok, "count"].to_numpy(np.float64) if "count" in edges else np.ones(len(s))
    n_hosts = len(host_seg)
    emb = np.zeros((n_hosts, d_out), np.float32)
    has = np.zeros(n_hosts, np.float32)
    info = {}
    for k in np.unique(host_seg):
        m = host_seg[s] == k
        if m.sum() < 10:
            continue
        nodes, inv = np.unique(np.r_[s[m], d[m]], return_inverse=True)
        ls, ld = inv[: m.sum()], inv[m.sum():]
        member = (host_seg[nodes] == k).astype(float)
        z, inf = train_segment_gat(ls, ld, w[m], member, seed * 100 + int(k), epochs, d_out)
        own = member.astype(bool)
        emb[nodes[own]] = z[own]
        has[nodes[own]] = 1.0
        info[str(int(k))] = inf
    m = has.astype(bool)
    if m.any():
        mu, sd = emb[m].mean(0), emb[m].std(0)
        emb[m] = (emb[m] - mu) / np.where(sd > 0, sd, 1)
    return emb, has, info


def augment_with_embeddings(view: dict, emb: np.ndarray, has: np.ndarray) -> dict:
    """view: split -> arrays (with 'ent' host codes). Appends [emb, has]."""
    out = {}
    for split, d in view.items():
        extra = np.c_[emb[d["ent"]], has[d["ent"]]].astype(np.float32)
        out[split] = dict(d) | {"X": np.c_[d["X"], extra].astype(np.float32)}
    return out
