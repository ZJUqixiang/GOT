import torch
from torch import nn


class GeoSetConv(nn.Module):
    """Aggregate local coordinate or feature differences with geometric edge features."""

    def __init__(self, in_channels, out_channels, edge_dim=9, normalize_coord_edge=False):
        super().__init__()
        self.edge_dim = edge_dim
        self.normalize_coord_edge = normalize_coord_edge
        if in_channels % 8 != 0:
            hidden_channels = out_channels // 2
        else:
            hidden_channels = (out_channels + in_channels) // 2

        self.fc1 = nn.Conv2d(in_channels + edge_dim, hidden_channels, 1, bias=False)
        self.gn1 = nn.GroupNorm(8, hidden_channels, affine=True)
        self.fc2 = nn.Conv1d(hidden_channels, out_channels, 1, bias=False)
        self.gn2 = nn.GroupNorm(8, out_channels, affine=True)
        self.fc3 = nn.Conv1d(out_channels, out_channels, 1, bias=False)
        self.gn3 = nn.GroupNorm(8, out_channels, affine=True)
        self.lrelu = nn.LeakyReLU(negative_slope=0.1)

    def forward(self, signal, graph):
        batch_size, num_points, channels = signal.shape
        signal = signal.reshape(batch_size * num_points, channels)
        neighbors = signal[graph.edges].reshape(-1, graph.k_neighbors, channels)
        edge_signal = neighbors - signal.view(batch_size * num_points, 1, channels)
        if self.normalize_coord_edge:
            edge_signal = edge_signal / graph.edge_scale.view(-1, graph.k_neighbors, 1)

        signal = torch.cat((edge_signal.view(-1, channels), graph.edge_feats), dim=-1)
        signal = signal.view(batch_size, num_points, graph.k_neighbors, channels + self.edge_dim)
        signal = signal.transpose(1, -1)
        signal = self.lrelu(self.gn1(self.fc1(signal)))
        signal = torch.max(signal, dim=2).values
        signal = self.lrelu(self.gn2(self.fc2(signal)))
        signal = self.lrelu(self.gn3(self.fc3(signal)))
        return signal.transpose(1, -1)
