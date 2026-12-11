import torch
from torch import nn

from .gconv import GeoSetConv
from .graph import ParGraph


class GeoDGCNN(nn.Module):
    """Extract 128-dimensional point descriptors with three graph-convolution stages."""

    def __init__(self, multi_scale_k):
        super().__init__()
        self.multi_scale_k = tuple(multi_scale_k)
        self.max_scale_index = self.multi_scale_k.index(max(self.multi_scale_k))
        self.feat_conv1_list = nn.ModuleList(
            GeoSetConv(2, 32, normalize_coord_edge=True) for _ in self.multi_scale_k
        )
        stage1_channels = 32 * len(self.multi_scale_k)
        self.feat_conv2 = GeoSetConv(stage1_channels, 192)
        self.feat_conv3 = GeoSetConv(192, 256)
        self.conv7 = nn.Sequential(
            nn.Conv1d(stage1_channels + 192 + 256, 256, 1, bias=False),
            nn.InstanceNorm1d(256, affine=True),
            nn.LeakyReLU(0.2),
        )
        self.conv8 = nn.Conv1d(256, 128, 1, bias=False)
        self.dropout = nn.Dropout(0.2)

    def forward(self, points):
        graphs = ParGraph.construct_multi_scale_graphs(points, self.multi_scale_k)
        g1 = torch.cat([conv(points, graph) for conv, graph in zip(self.feat_conv1_list, graphs)], dim=-1)
        max_graph = graphs[self.max_scale_index]
        g2 = self.feat_conv2(g1, max_graph)
        g3 = self.feat_conv3(g2, max_graph)
        mid = torch.cat([features.transpose(1, 2).contiguous() for features in (g1, g2, g3)], dim=1)
        if points.size(1) == 1:
            # A single point has zero spatial variance, leaving only the affine bias before activation.
            normalized = self.conv7[1].bias.view(1, -1, 1).expand(points.size(0), -1, -1)
            features = self.conv7[2](normalized)
        else:
            features = self.conv7(mid)
        return self.conv8(self.dropout(features))
