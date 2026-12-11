import torch
from torch import nn


class GeoSetConv(nn.Module):
    """Aggregate point-feature differences and local edge geometry."""

    def __init__(self, in_channels, out_channels, normalize_coord_edge=False, *, edge_dim=6):
        super().__init__()
        self.normalize_coord_edge = normalize_coord_edge
        self.edge_dim = edge_dim
        if in_channels % 8:
            hidden_channels = out_channels // 2
        else:
            hidden_channels = (in_channels + out_channels) // 2

        self.fc1 = nn.Conv2d(in_channels + edge_dim, hidden_channels, 1, bias=False)
        self.gn1 = nn.GroupNorm(8, hidden_channels, affine=True)
        self.fc2 = nn.Conv1d(hidden_channels, out_channels, 1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_channels, affine=True)
        self.fc3 = nn.Conv1d(out_channels, out_channels, 1, bias=False)
        self.gn3 = nn.GroupNorm(8, out_channels, affine=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, signal, graph):
        batch, count, channels = signal.shape
        signal = signal.reshape(batch * count, channels)
        neighbors = signal[graph.edges].reshape(-1, graph.k_neighbors, channels)
        differences = neighbors - signal.view(batch * count, 1, channels)
        if self.normalize_coord_edge:
            differences = differences / graph.edge_scale.view(-1, graph.k_neighbors, 1)

        edges = torch.cat((differences.view(-1, channels), graph.edge_feats), dim=-1)
        edges = edges.view(batch, count, graph.k_neighbors, channels + self.edge_dim).transpose(1, -1)
        features = self.lrelu(self.gn1(self.fc1(edges))).max(dim=2).values
        features = self.lrelu(self.gn2(self.fc2(features)))
        features = self.lrelu(self.gn3(self.fc3(features)))
        return features.transpose(1, -1)
