"""Pure-PyTorch node classification baselines & spatial graph models (MLP, GCN, GATv2)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def _edge_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Compute numerically stable softmax over incoming edges per destination node.

    scores: (E, H)
    dst: (E,) destination node indices in [0, num_nodes)
    """
    H = scores.size(1)
    idx = dst.unsqueeze(1).expand(-1, H)
    max_per_dst = torch.full((num_nodes, H), -1e9, device=scores.device, dtype=scores.dtype)
    max_per_dst.scatter_reduce_(0, idx, scores, reduce="amax", include_self=True)
    exp_scores = torch.exp(scores - max_per_dst[dst])
    denom = torch.zeros((num_nodes, H), device=scores.device, dtype=scores.dtype)
    denom.index_add_(0, dst, exp_scores)
    return exp_scores / denom[dst].clamp(min=1e-9)


class NodeMLP(nn.Module):
    """No-graph control: classifies each nucleus from its own embedding + morphology."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x, edge_index=None, edge_attr=None):
        return self.net(x)


class GCNLayer(nn.Module):
    """Degree-normalized message passing with residual self-projection."""

    def __init__(self, in_dim: int, out_dim: int, dropout: float = 0.3):
        super().__init__()
        self.lin_self = nn.Linear(in_dim, out_dim)
        self.lin_nbr = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        h_self = self.lin_self(x)
        if edge_index.numel() == 0:
            return F.gelu(self.norm(h_self))

        src, dst = edge_index[0], edge_index[1]
        deg = torch.zeros(N, device=x.device, dtype=x.dtype)
        deg.index_add_(0, dst, torch.ones_like(dst, dtype=x.dtype))
        inv_sqrt = deg.clamp(min=1.0).pow(-0.5)
        w = inv_sqrt[src] * inv_sqrt[dst]

        msg = self.lin_nbr(x[src]) * w.unsqueeze(1)
        aggr = torch.zeros((N, h_self.size(1)), device=x.device, dtype=x.dtype)
        aggr.index_add_(0, dst, msg)
        return F.gelu(self.norm(h_self + self.drop(aggr)))


class NodeGCN(nn.Module):
    """Two-layer GCN with input projection and residual connections."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gcn1 = GCNLayer(hidden_dim, hidden_dim, dropout=dropout)
        self.gcn2 = GCNLayer(hidden_dim, hidden_dim, dropout=dropout)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, edge_attr=None):
        h = self.in_proj(x)
        h = h + self.gcn1(h, edge_index)
        h = h + self.gcn2(h, edge_index)
        return self.head(h)


class GATv2Layer(nn.Module):
    """Multi-head GATv2 layer supporting edge attributes and residual self-projection."""

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, edge_dim: int = 3, dropout: float = 0.3):
        super().__init__()
        assert out_dim % heads == 0, "out_dim must be divisible by heads"
        self.heads = heads
        self.head_dim = out_dim // heads

        self.W_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.W_src = nn.Linear(in_dim, out_dim, bias=False)
        self.W_edge = nn.Linear(edge_dim, out_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(heads, self.head_dim))
        nn.init.xavier_uniform_(self.attn)

        self.res_proj = nn.Linear(in_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
                return_attn: bool = False):
        N = x.size(0)
        res = self.res_proj(x)
        if edge_index.numel() == 0:
            out = F.gelu(self.norm(res))
            return (out, None) if return_attn else out

        src, dst = edge_index[0], edge_index[1]
        h_dst = self.W_dst(x).view(N, self.heads, self.head_dim)
        h_src = self.W_src(x).view(N, self.heads, self.head_dim)
        e_emb = self.W_edge(edge_attr).view(-1, self.heads, self.head_dim)

        pair = F.leaky_relu(h_dst[dst] + h_src[src] + e_emb, negative_slope=0.2)
        scores = (pair * self.attn.unsqueeze(0)).sum(dim=-1)  # (E, H)
        alpha = _edge_softmax(scores, dst, N)
        alpha_drop = self.drop(alpha)

        msg = h_src[src] * alpha_drop.unsqueeze(-1)
        aggr = torch.zeros((N, self.heads, self.head_dim), device=x.device, dtype=x.dtype)
        aggr.index_add_(0, dst, msg)
        out = F.gelu(self.norm(res + aggr.reshape(N, -1)))
        return (out, alpha) if return_attn else out


class NodeGATv2(nn.Module):
    """Two-layer multi-head GATv2 with residual skip connections."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, heads: int = 4,
                 edge_dim: int = 3, num_classes: int = 4, dropout: float = 0.3):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gat1 = GATv2Layer(hidden_dim, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.gat2 = GATv2Layer(hidden_dim, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x, edge_index, edge_attr, return_attn: bool = False):
        h = self.in_proj(x)
        h1 = self.gat1(h, edge_index, edge_attr)
        h = h + h1
        if return_attn:
            h2, alpha = self.gat2(h, edge_index, edge_attr, return_attn=True)
            h = h + h2
            return self.head(h), alpha
        h = h + self.gat2(h, edge_index, edge_attr)
        return self.head(h)


class ROIGATv2(nn.Module):
    """Graph-level GATv2 with gated attention pooling over all nuclei in a tissue ROI."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, heads: int = 4,
                 edge_dim: int = 3, num_classes: int = 4, dropout: float = 0.35):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
        self.gat1 = GATv2Layer(hidden_dim, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=dropout)
        self.gat2 = GATv2Layer(hidden_dim, hidden_dim, heads=heads, edge_dim=edge_dim, dropout=dropout)

        self.pool_gate = nn.Sequential(nn.Linear(hidden_dim, 64), nn.Tanh(), nn.Linear(64, 1))
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))

    def encode(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor,
               batch_vec: torch.Tensor, num_graphs: int) -> torch.Tensor:
        if x.size(0) == 0:
            return torch.zeros((num_graphs, self.hidden_dim), device=x.device, dtype=x.dtype)
        h = self.in_proj(x)
        h = h + self.gat1(h, edge_index, edge_attr)
        h = h + self.gat2(h, edge_index, edge_attr)

        raw_scores = self.pool_gate(h)  # (N, 1)
        alpha = _edge_softmax(raw_scores, batch_vec, num_graphs)  # (N, 1) normalized per graph
        out = torch.zeros((num_graphs, self.hidden_dim), device=x.device, dtype=x.dtype)
        out.index_add_(0, batch_vec, h * alpha)
        return out

    def forward(self, x, edge_index, edge_attr, batch_vec, num_graphs: int):
        g_emb = self.encode(x, edge_index, edge_attr, batch_vec, num_graphs)
        return self.head(g_emb), g_emb
