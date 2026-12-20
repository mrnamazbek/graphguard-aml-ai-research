"""Pure PyTorch strictly causal GNNs (GraphSAGE, GATv2) and Tabular ResMLP."""

from __future__ import annotations

import copy
import sys
import time
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

if sys.platform == "darwin" and torch.get_num_threads() > 1:
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


def _to_tensor_times(node_times: torch.Tensor | np.ndarray) -> torch.Tensor:
    if isinstance(node_times, torch.Tensor):
        return node_times.view(-1)
    return torch.as_tensor(np.asarray(node_times).ravel())


def filter_causal_edges(
    edge_index: torch.Tensor,
    node_times: torch.Tensor | np.ndarray,
    strict: bool = False,
) -> torch.Tensor:
    """Keep ONLY directed edges (u -> v) where time[u] <= time[v] (or < if strict).

    Guarantees zero future-to-past message leakage across temporal graphs.
    """
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError(f"Expected edge_index shape (2, E), got {tuple(edge_index.shape)}")
    if edge_index.shape[1] == 0:
        return edge_index.long()

    times = _to_tensor_times(node_times).to(edge_index.device)
    src, dst = edge_index[0].long(), edge_index[1].long()
    mask = times[src] < times[dst] if strict else times[src] <= times[dst]
    return edge_index[:, mask].long()


def build_causal_sequence_edges(
    node_times: np.ndarray | torch.Tensor,
    entity_ids: np.ndarray | torch.Tensor,
    max_prev: int = 3,
    strict: bool = True,
) -> torch.Tensor:
    """Build directed causal edges prev_tx -> curr_tx for shared entities (< t)."""
    times = np.asarray(node_times).ravel()
    entities = np.asarray(entity_ids).ravel()
    if len(times) != len(entities):
        raise ValueError("node_times and entity_ids must have identical length.")

    order = np.lexsort((times, entities))
    src_list: list[int] = []
    dst_list: list[int] = []

    n = len(order)
    i = 0
    while i < n:
        ent = entities[order[i]]
        j = i + 1
        while j < n and entities[order[j]] == ent:
            j += 1
        # Nodes order[i:j] share `ent` and are sorted by time ascending
        group = order[i:j]
        for pos in range(1, len(group)):
            curr = int(group[pos])
            t_curr = times[curr]
            added = 0
            for prev_pos in range(pos - 1, -1, -1):
                prev = int(group[prev_pos])
                if strict and not (times[prev] < t_curr):
                    continue
                if not strict and not (times[prev] <= t_curr):
                    continue
                src_list.append(prev)
                dst_list.append(curr)
                added += 1
                if added >= max_prev:
                    break
        i = j

    if not src_list:
        return torch.empty((2, 0), dtype=torch.long)
    return torch.tensor([src_list, dst_list], dtype=torch.long)


class FocalLoss(nn.Module):
    """Numerically stable binary Focal Loss with optional positive class weight."""

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        pos_weight: float | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        if pos_weight is not None and not isinstance(pos_weight, torch.Tensor):
            pos_weight = torch.tensor(float(pos_weight), dtype=torch.float32)
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_1d = logits.view(-1)
        targets_1d = targets.view(-1).to(logits_1d.dtype)
        pw = self.pos_weight.to(logits_1d.device) if self.pos_weight is not None else None
        bce = F.binary_cross_entropy_with_logits(
            logits_1d, targets_1d, pos_weight=pw, reduction="none"
        )
        if self.gamma <= 0.0:
            return bce.mean()
        probs = torch.sigmoid(logits_1d)
        p_t = probs * targets_1d + (1.0 - probs) * (1.0 - targets_1d)
        alpha_t = self.alpha * targets_1d + (1.0 - self.alpha) * (1.0 - targets_1d)
        focal_weight = alpha_t * torch.pow((1.0 - p_t).clamp(min=1e-6), self.gamma)
        return (focal_weight * bce).mean()


class _ResMLPBlock(nn.Module):
    """Residual block: Linear -> LayerNorm -> SiLU -> Dropout -> Residual."""

    def __init__(self, dim: int, dropout: float) -> None:
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.act(self.norm(self.lin(x))))


class TabularResMLP(nn.Module):
    """2-block Residual MLP baseline without graph message passing."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_blocks: int = 2,
        dropout: float = 0.2,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.LayerNorm(hidden_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList(
            [_ResMLPBlock(hidden_channels, dropout) for _ in range(num_blocks)]
        )
        self.head = nn.Linear(hidden_channels, out_channels)
        self.out_channels = out_channels

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        node_times: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del edge_index, node_times
        h = self.in_proj(x)
        for block in self.blocks:
            h = block(h)
        return h

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor | None = None,
        node_times: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = self.head(self.encode(x, edge_index, node_times))
        return logits.squeeze(-1) if self.out_channels == 1 else logits


def _mean_aggregate(
    h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
) -> torch.Tensor:
    """Mean-pool neighbor features h[src] onto target indices dst via index_add_."""
    n_nodes = h.shape[0]
    agg = torch.zeros_like(h)
    if src.numel() == 0:
        return agg
    agg.index_add_(0, dst, h[src])
    deg = torch.zeros((n_nodes, 1), device=h.device, dtype=h.dtype)
    ones = torch.ones((src.numel(), 1), device=h.device, dtype=h.dtype)
    deg.index_add_(0, dst, ones)
    return agg / deg.clamp(min=1.0)


class _DirectedGraphSAGELayer(nn.Module):
    """Single Directed GraphSAGE layer with self, incoming, and outgoing mean aggregators."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.lin_self = nn.Linear(in_channels, out_channels)
        self.lin_in = nn.Linear(in_channels, out_channels, bias=False)
        self.lin_out = nn.Linear(in_channels, out_channels, bias=False)
        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Linear(in_channels, out_channels, bias=False)
        )
        self.norm = nn.LayerNorm(out_channels)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,
        in_src: torch.Tensor,
        in_dst: torch.Tensor,
        out_src: torch.Tensor,
        out_dst: torch.Tensor,
    ) -> torch.Tensor:
        mean_in = _mean_aggregate(h, in_src, in_dst)
        mean_out = _mean_aggregate(h, out_src, out_dst)
        msg = F.relu(self.lin_self(h) + self.lin_in(mean_in) + self.lin_out(mean_out))
        return self.drop(self.norm(msg + self.skip(h)))


def _split_causal_in_out(
    edge_index: torch.Tensor,
    node_times: torch.Tensor | np.ndarray | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (in_src, in_dst, out_src, out_dst) enforcing causality if node_times given."""
    if edge_index.shape[1] == 0:
        empty = torch.empty(0, dtype=torch.long, device=edge_index.device)
        return empty, empty, empty, empty

    src, dst = edge_index[0].long(), edge_index[1].long()
    if node_times is None:
        # Incoming: src -> dst; Outgoing aggregated at src from dst -> src
        return src, dst, dst, src

    times = _to_tensor_times(node_times).to(edge_index.device)
    in_mask = times[src] <= times[dst]
    # Outgoing aggregation pulls h[dst] into src; strictly causal only when times[dst] <= times[src]
    out_mask = times[dst] <= times[src]
    return src[in_mask], dst[in_mask], dst[out_mask], src[out_mask]


class CausalGraphSAGE(nn.Module):
    """2-layer inductive Directed GraphSAGE with residual skips & LayerNorm."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            self.layers.append(_DirectedGraphSAGELayer(in_dim, hidden_channels, dropout))
        self.head = nn.Linear(hidden_channels, out_channels)
        self.out_channels = out_channels

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        node_times: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        in_src, in_dst, out_src, out_dst = _split_causal_in_out(edge_index, node_times)
        h = x
        for layer in self.layers:
            h = layer(h, in_src, in_dst, out_src, out_dst)
        return h

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        node_times: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        logits = self.head(self.encode(x, edge_index, node_times))
        return logits.squeeze(-1) if self.out_channels == 1 else logits


class _DirectedGATv2Layer(nn.Module):
    """Directed GATv2 layer (Brody et al., ICLR 2022) using pure PyTorch scatter ops."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        heads: int = 4,
        dropout: float = 0.2,
        negative_slope: float = 0.2,
    ) -> None:
        super().__init__()
        if out_channels % heads != 0:
            raise ValueError(
                f"out_channels ({out_channels}) must be divisible by heads ({heads})."
            )
        self.heads = heads
        self.head_dim = out_channels // heads
        self.out_channels = out_channels
        self.dropout = dropout
        self.negative_slope = negative_slope

        self.w_l = nn.Linear(in_channels, out_channels, bias=False)
        self.w_r = nn.Linear(in_channels, out_channels, bias=False)
        self.attn = nn.Parameter(torch.empty(1, heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn)

        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Linear(in_channels, out_channels, bias=False)
        )
        self.norm = nn.LayerNorm(out_channels)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)

    def forward(
        self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
    ) -> torch.Tensor:
        n_nodes = h.shape[0]
        h_l = self.w_l(h).view(n_nodes, self.heads, self.head_dim)
        h_r = self.w_r(h).view(n_nodes, self.heads, self.head_dim)

        out = torch.zeros(
            (n_nodes, self.heads, self.head_dim), device=h.device, dtype=h.dtype
        )
        if src.numel() > 0:
            z = F.leaky_relu(h_l[dst] + h_r[src], negative_slope=self.negative_slope)
            e = (z * self.attn).sum(dim=-1)  # (E, H)

            # Segment softmax over incoming edges grouped by dst
            max_per_dst = torch.full(
                (n_nodes, self.heads), float("-inf"), device=h.device, dtype=h.dtype
            )
            dst_expand = dst.unsqueeze(-1).expand(-1, self.heads)
            max_per_dst.scatter_reduce_(0, dst_expand, e, reduce="amax", include_self=True)

            exp_e = torch.exp(e - max_per_dst[dst])
            sum_per_dst = torch.zeros(
                (n_nodes, self.heads), device=h.device, dtype=h.dtype
            )
            sum_per_dst.index_add_(0, dst, exp_e)

            alpha = exp_e / sum_per_dst[dst].clamp(min=1e-12)
            alpha = F.dropout(alpha, p=self.dropout, training=self.training)
            out.index_add_(0, dst, alpha.unsqueeze(-1) * h_r[src])

        out_flat = out.reshape(n_nodes, self.out_channels)
        return self.drop(self.act(self.norm(out_flat + self.skip(h))))


class CausalGATv2(nn.Module):
    """2-layer Directed GATv2 with dynamic attention, residual skips, and LayerNorm."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 128,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.2,
        out_channels: int = 1,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            in_dim = in_channels if i == 0 else hidden_channels
            self.layers.append(
                _DirectedGATv2Layer(in_dim, hidden_channels, heads=heads, dropout=dropout)
            )
        self.head = nn.Linear(hidden_channels, out_channels)
        self.out_channels = out_channels

    def encode(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        node_times: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        causal_ei = (
            filter_causal_edges(edge_index, node_times)
            if node_times is not None
            else edge_index.long()
        )
        src, dst = causal_ei[0], causal_ei[1]
        h = x
        for layer in self.layers:
            h = layer(h, src, dst)
        return h

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        node_times: torch.Tensor | np.ndarray | None = None,
    ) -> torch.Tensor:
        logits = self.head(self.encode(x, edge_index, node_times))
        return logits.squeeze(-1) if self.out_channels == 1 else logits


@torch.no_grad()
def extract_gnn_embeddings(
    model: nn.Module,
    x: torch.Tensor | np.ndarray,
    edge_index: torch.Tensor | None = None,
    node_times: torch.Tensor | np.ndarray | None = None,
) -> np.ndarray:
    """Extract penultimate node/event embeddings for Hybrid GraphGuard models."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    x_t = (
        x.to(device=device, dtype=torch.float32)
        if isinstance(x, torch.Tensor)
        else torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)
    )
    ei_t = edge_index.to(device=device, dtype=torch.long) if edge_index is not None else None
    emb = model.encode(x_t, ei_t, node_times=node_times)
    if was_training:
        model.train()
    return emb.detach().cpu().numpy().astype(np.float32, copy=False)


def _instantiate_gnn(
    arch: Literal["tabular_mlp", "causal_graphsage", "causal_gatv2"],
    in_channels: int,
    hidden_channels: int,
    dropout: float,
    heads: int,
) -> nn.Module:
    if arch == "tabular_mlp":
        return TabularResMLP(in_channels, hidden_channels=hidden_channels, dropout=dropout)
    if arch == "causal_graphsage":
        return CausalGraphSAGE(in_channels, hidden_channels=hidden_channels, dropout=dropout)
    if arch == "causal_gatv2":
        return CausalGATv2(
            in_channels, hidden_channels=hidden_channels, heads=heads, dropout=dropout
        )
    raise ValueError(f"Unknown architecture: {arch}")


def fit_predict_causal_gnn(
    arch: Literal["tabular_mlp", "causal_graphsage", "causal_gatv2"],
    X: np.ndarray,
    y: np.ndarray,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    edge_index: torch.Tensor | None = None,
    node_times: np.ndarray | torch.Tensor | None = None,
    hidden_channels: int = 128,
    heads: int = 4,
    dropout: float = 0.2,
    lr: float = 2e-3,
    weight_decay: float = 1e-4,
    epochs: int = 120,
    patience: int = 20,
    seed: int = 42,
    use_focal_loss: bool = True,
    device: str = "cpu",
) -> dict[str, Any]:
    """Train a neural architecture strictly on train_mask with Val AP early stopping.

    Scaling and imputation fit strictly on X[train_mask]. Causal edge filtering
    strips any future-to-past edge when node_times is supplied.
    """
    t0 = time.perf_counter()
    np.random.seed(seed)
    torch.manual_seed(seed)

    X_arr = np.asarray(X, dtype=np.float32)
    y_arr = np.asarray(y, dtype=np.int64).ravel()
    tr_m = np.asarray(train_mask, dtype=bool)
    va_m = np.asarray(val_mask, dtype=bool)
    te_m = np.asarray(test_mask, dtype=bool)

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_tr_clean = scaler.fit_transform(imputer.fit_transform(X_arr[tr_m]))
    X_scaled = np.empty_like(X_arr, dtype=np.float32)
    X_scaled[tr_m] = X_tr_clean
    non_tr = ~tr_m
    if np.any(non_tr):
        X_scaled[non_tr] = scaler.transform(imputer.transform(X_arr[non_tr]))

    dev = torch.device(device)
    x_t = torch.as_tensor(X_scaled, dtype=torch.float32, device=dev)
    y_t = torch.as_tensor(y_arr, dtype=torch.float32, device=dev)
    tr_idx = torch.as_tensor(tr_m, dtype=torch.bool, device=dev)
    va_idx = torch.as_tensor(va_m, dtype=torch.bool, device=dev)

    if edge_index is None:
        ei_t = torch.empty((2, 0), dtype=torch.long, device=dev)
    else:
        ei_t = edge_index.to(device=dev, dtype=torch.long)
        if node_times is not None:
            ei_t = filter_causal_edges(ei_t, node_times, strict=False)

    model = _instantiate_gnn(
        arch=arch,
        in_channels=X_scaled.shape[1],
        hidden_channels=hidden_channels,
        dropout=dropout,
        heads=heads,
    ).to(dev)

    n_pos = max(int(y_arr[tr_m].sum()), 1)
    n_neg = max(int((y_arr[tr_m] == 0).sum()), 1)
    pos_weight = min(n_neg / n_pos, 20.0)
    criterion: nn.Module = (
        FocalLoss(alpha=0.25, gamma=2.0, pos_weight=pos_weight)
        if use_focal_loss
        else FocalLoss(alpha=0.5, gamma=0.0, pos_weight=pos_weight)
    ).to(dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_ap = -1.0
    best_state = copy.deepcopy(model.state_dict())
    stale_epochs = 0
    y_va = y_arr[va_m]
    has_both_val_classes = len(np.unique(y_va)) >= 2

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        logits = model(x_t, ei_t, node_times=node_times)
        loss = criterion(logits[tr_idx], y_t[tr_idx])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_probs = torch.sigmoid(model(x_t, ei_t, node_times=node_times)[va_idx]).cpu().numpy()
        val_ap = (
            float(average_precision_score(y_va, val_probs))
            if has_both_val_classes
            else float(-loss.item())
        )
        if val_ap > best_val_ap + 1e-6:
            best_val_ap = val_ap
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        all_probs = torch.sigmoid(model(x_t, ei_t, node_times=node_times)).cpu().numpy().astype(np.float64)
        all_probs = np.clip(all_probs, 0.0, 1.0)
    all_emb = extract_gnn_embeddings(model, x_t, ei_t, node_times=node_times)

    return {
        "val_scores": all_probs[va_m],
        "test_scores": all_probs[te_m],
        "fit_sec": float(time.perf_counter() - t0),
        "model": model,
        "best_val_ap": float(best_val_ap),
        "train_embeddings": all_emb[tr_m],
        "val_embeddings": all_emb[va_m],
        "test_embeddings": all_emb[te_m],
    }
