"""Experimental weighted graph encoders; kept separate from the production GNN."""

import math

import torch
from torch import nn


class WeightedGraphNet(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 32, layers: int = 1,
                 dropout: float = 0.2, residual: bool = False, attention: bool = False):
        super().__init__()
        if layers not in (1, 2, 3):
            raise ValueError("layers must be 1, 2, or 3")
        if attention and layers != 1:
            raise ValueError("The experimental attention encoder supports one layer")
        self.layers = layers
        self.residual = residual
        self.attention = attention
        self.dropout = nn.Dropout(dropout)
        if attention:
            self.project = nn.Linear(input_dim, hidden_dim, bias=False)
            self.attn_src = nn.Parameter(torch.empty(hidden_dim))
            self.attn_dst = nn.Parameter(torch.empty(hidden_dim))
            nn.init.xavier_uniform_(self.project.weight)
            nn.init.normal_(self.attn_src, std=hidden_dim ** -0.5)
            nn.init.normal_(self.attn_dst, std=hidden_dim ** -0.5)
            self.skip = nn.Linear(input_dim, hidden_dim, bias=False) if residual else None
            self.classifier = nn.Linear(hidden_dim, 1)
        else:
            dims = [input_dim] + [hidden_dim] * layers
            self.convs = nn.ModuleList(nn.Linear(dims[i], dims[i + 1]) for i in range(layers))
            self.skips = nn.ModuleList(
                [nn.Linear(input_dim, hidden_dim, bias=False) for _ in range(layers)]
                if residual else []
            )
            self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if self.attention:
            h = self.project(x)
            edge = adjacency.coalesce()
            src, dst = edge.indices()
            prior = edge.values().clamp_min(1e-12).log()
            logits = torch.nn.functional.leaky_relu(
                h[src].matmul(self.attn_src) + h[dst].matmul(self.attn_dst) + prior,
                negative_slope=0.2,
            )
            maxima = torch.full((h.shape[0],), -torch.inf, device=h.device)
            maxima.scatter_reduce_(0, dst, logits, reduce="amax", include_self=True)
            weights = torch.exp(logits - maxima[dst])
            denom = torch.zeros_like(maxima).scatter_add_(0, dst, weights).clamp_min(1e-12)
            weights = weights / denom[dst]
            aggregate = torch.zeros_like(h).index_add_(0, dst, h[src] * weights[:, None])
            if self.skip is not None:
                aggregate = aggregate + self.skip(x)
            return self.classifier(self.dropout(torch.relu(aggregate))).squeeze(-1)

        original = x
        h = x
        for layer, conv in enumerate(self.convs):
            h = torch.sparse.mm(adjacency, h)
            h = conv(h)
            if self.residual:
                h = h + self.skips[layer](original)
            h = torch.relu(h)
            if layer + 1 < self.layers:
                h = self.dropout(h)
        return self.classifier(self.dropout(h)).squeeze(-1)
