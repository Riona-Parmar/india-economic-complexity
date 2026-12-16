"""Small weighted product graph network built with native PyTorch sparse ops."""

import torch
from torch import nn


class ProductGCN(nn.Module):
    """One normalized weighted graph-convolution layer and a node classifier."""

    def __init__(self, input_dim: int, hidden_dim: int = 32, dropout: float = 0.2):
        super().__init__()
        self.project = nn.Linear(input_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        aggregated = torch.sparse.mm(adjacency, x)
        hidden = torch.relu(self.project(aggregated))
        return self.classifier(self.dropout(hidden)).squeeze(-1)
