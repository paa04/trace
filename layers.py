# encoding: utf-8

import torch
from torch_geometric.nn import GCNConv, GATConv
from math import sqrt


class PositionalGAT(torch.nn.Module):
    """Two-layer GAT with positional (location) embedding injection between layers."""

    def __init__(self, in_channels, out_channels, n_heads, location_embedding_dim,
                 filters_1, filters_2, dropout):
        super().__init__()
        self.dropout = dropout

        self.gat_1 = GATConv(
            in_channels=in_channels,
            out_channels=filters_1,
            heads=n_heads,
            dropout=0.1,
        )
        self.gat_2 = GATConv(
            in_channels=filters_1 * n_heads + location_embedding_dim,
            out_channels=out_channels,
            heads=n_heads,
            dropout=0.1,
            concat=False,
        )

    def forward(self, edge_indices, features, location_embedding):
        x = torch.cat((features, location_embedding), dim=-1)
        x = torch.nn.functional.relu(self.gat_1(x, edge_indices))
        x = torch.nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = torch.cat((x, location_embedding), dim=-1)
        x = self.gat_2(x, edge_indices)
        return x


class PositionalGCN(torch.nn.Module):
    """Two-layer GCN with positional (location) embedding injection between layers.

    Args:
        in_channels:  Node input feature dimension (including location embedding).
        out_channels: Node output embedding dimension.
        location_embedding_dim: Size of positional embedding re-injected after layer 1.
        filters_1: Hidden dimension after first convolution.
        filters_2: (unused, kept for config compatibility).
        dropout: Dropout probability between layers.
    """

    def __init__(self, in_channels, out_channels, location_embedding_dim,
                 filters_1, filters_2, dropout):
        super().__init__()
        self.dropout = dropout

        self.conv_1 = GCNConv(in_channels, filters_1)
        self.conv_2 = GCNConv(filters_1 + location_embedding_dim, out_channels)

    def forward(self, edge_indices, features, location_embedding):
        """
        Args:
            edge_indices: [2, num_edges] edge index tensor.
            features: [N, in_channels] node features (already includes location embedding).
            location_embedding: [N, location_embedding_dim] positional embedding.
        """
        x = torch.cat((features, location_embedding), dim=-1)
        x = torch.nn.functional.relu(self.conv_1(x, edge_indices))
        x = torch.nn.functional.dropout(x, p=self.dropout, training=self.training)
        x = torch.cat((x, location_embedding), dim=-1)
        x = self.conv_2(x, edge_indices)
        return x


class MultiHeadAttention(torch.nn.Module):
    """Scaled dot-product multi-head attention (no masking).

    Operates on a sequence of node embeddings and lets each node attend
    to every other node in the cascade.

    Args:
        num_heads: Number of attention heads.
        dim_in: Input embedding dimension.
        dim_k: Total query/key dimension (split across heads).
        dim_v: Total value dimension (split across heads).
    """

    def __init__(self, num_heads, dim_in, dim_k, dim_v):
        super().__init__()
        assert dim_k % num_heads == 0 and dim_v % num_heads == 0, \
            "dim_k and dim_v must be divisible by num_heads"

        self.num_heads = num_heads
        self.dim_in = dim_in
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.scale = 1.0 / sqrt(dim_k // num_heads)

        self.proj_q = torch.nn.Linear(dim_in, dim_k, bias=False)
        self.proj_k = torch.nn.Linear(dim_in, dim_k, bias=False)
        self.proj_v = torch.nn.Linear(dim_in, dim_v, bias=False)

    def forward(self, x, mask=None):
        """
        Args:
            x: [batch, seq_len, dim_in]
            mask: [batch, seq_len] bool — True for real tokens, False for padding.
                  If None, no masking is applied.
        Returns:
            [batch, seq_len, dim_v]
        """
        batch, seq_len, _ = x.shape
        nh = self.num_heads
        dk = self.dim_k // nh
        dv = self.dim_v // nh

        q = self.proj_q(x).reshape(batch, seq_len, nh, dk).transpose(1, 2)
        k = self.proj_k(x).reshape(batch, seq_len, nh, dk).transpose(1, 2)
        v = self.proj_v(x).reshape(batch, seq_len, nh, dv).transpose(1, 2)

        attn_weights = torch.matmul(q, k.transpose(2, 3)) * self.scale  # [batch, nh, seq, seq]
        if mask is not None:
            # mask: [batch, seq] → [batch, 1, 1, seq] — mask out padding keys
            attn_weights = attn_weights.masked_fill(~mask[:, None, None, :], float("-inf"))
        attn_weights = torch.softmax(attn_weights, dim=-1)
        # Replace NaN from all-padding rows (softmax of all -inf) with zeros
        attn_weights = torch.where(torch.isfinite(attn_weights), attn_weights, torch.zeros_like(attn_weights))
        out = torch.matmul(attn_weights, v)  # [batch, nh, seq, dv]
        out = out.transpose(1, 2).reshape(batch, seq_len, self.dim_v)
        return out


class PredictionHead(torch.nn.Module):
    """Dual-head MLP: separate prediction heads for GAT and GCN branches.

    Each head: Linear -> Dropout -> Linear -> Dropout -> Linear.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, dropout):
        super().__init__()

        def _make_head():
            # NOTE: no activation between linear layers — the head is effectively
            # linear at eval time. Adding ReLU here requires retraining from scratch.
            return torch.nn.Sequential(
                torch.nn.Linear(input_dim, hidden_dim),
                torch.nn.Dropout(p=dropout),
                torch.nn.Linear(hidden_dim, hidden_dim),
                torch.nn.Dropout(p=dropout),
                torch.nn.Linear(hidden_dim, output_dim),
            )

        self.gat_head = _make_head()
        self.gcn_head = _make_head()

    def forward(self, gat_features, gcn_features):
        return self.gat_head(gat_features), self.gcn_head(gcn_features)


class FusionGate(torch.nn.Module):
    """Learnable convex combination of two branch predictions.

    Maintains two unconstrained logits that are normalized via softmax
    to produce non-negative weights summing to 1.
    """

    def __init__(self):
        super().__init__()
        self.omega_logits = torch.nn.Parameter(torch.tensor([0.0, 0.0]))

    def forward(self, x):
        """
        Args:
            x: [2] (single sample) or [batch, 2] (batched predictions).
        Returns:
            (prediction, omega_gat, omega_gcn)
        """
        omega = torch.softmax(self.omega_logits, dim=0)
        if x.dim() == 1:
            prediction = torch.sum(omega * x, dim=0, keepdim=True)
        else:
            prediction = torch.sum(x * omega.unsqueeze(0), dim=1, keepdim=True)
        return prediction, omega[0], omega[1]


# ---------------------------------------------------------------------------
# Backward-compatible aliases so existing checkpoints and imports keep working
# ---------------------------------------------------------------------------
Positional_GAT = PositionalGAT
Positional_GCN = PositionalGCN
MultiHeadGraphAttention = MultiHeadAttention
dens_Net = PredictionHead
fuse_gate = FusionGate
