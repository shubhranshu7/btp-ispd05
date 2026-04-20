from __future__ import annotations

import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import HypergraphConv


class GnnEncoder(nn.Module):
    def __init__(
        self,
        in_dim: int = 5,
        hidden_dim: int = 64,
        out_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.convs = nn.ModuleList(
            [HypergraphConv(dims[i], dims[i + 1]) for i in range(len(dims) - 1)]
        )
        self.dropout = float(dropout)
        self.act = nn.ReLU()

    def forward(self, data: Data) -> torch.Tensor:
        if not hasattr(data, "hyperedge_index"):
            raise ValueError("Expected Data.hyperedge_index for hypergraph convolution")
        x = data.x
        hyperedge_index = data.hyperedge_index
        for i, conv in enumerate(self.convs):
            x = conv(x, hyperedge_index)
            if i != len(self.convs) - 1:
                x = self.act(x)
                x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        return x

    @torch.no_grad()
    def embed(self, data: Data, device: torch.device | str = "cpu") -> torch.Tensor:
        was_training = self.training
        self.eval()
        self.to(device)
        data = data.to(device)
        emb = self.forward(data)
        if was_training:
            self.train()
        return emb
