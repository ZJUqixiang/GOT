import torch
from torch import nn

from .gconv import GeoSetConv
from .graph import ParGraph
from .model import DEFAULT_MULTI_SCALE_K


class GeoDGCNN(nn.Module):
    """Extract 128-dimensional descriptors for points in a 3D cloud."""

    def __init__(self, multi_scale_k=DEFAULT_MULTI_SCALE_K):
        super().__init__()
        self.multi_scale_k = tuple(multi_scale_k)
        if not self.multi_scale_k or min(self.multi_scale_k) < 1:
            raise ValueError("multi_scale_k must contain positive neighbor counts")
        self.max_scale_index = self.multi_scale_k.index(max(self.multi_scale_k))

        self.feat_conv1_list = nn.ModuleList(
            GeoSetConv(3, 32, normalize_coord_edge=True)
            for _ in self.multi_scale_k
        )
        stage1_channels = 32 * len(self.multi_scale_k)
        self.feat_conv2 = GeoSetConv(stage1_channels, 192)
        self.feat_conv3 = GeoSetConv(192, 256)

        self.conv7 = nn.Sequential(
            nn.Conv1d(stage1_channels + 192 + 256, 256, 1, bias=False),
            nn.InstanceNorm1d(256, affine=True),
            nn.LeakyReLU(negative_slope=0.2),
        )
        self.dropout = nn.Dropout(p=0.2)
        self.conv8 = nn.Conv1d(256, 128, 1, bias=False)

    def forward(self, points):
        graphs = ParGraph.construct_multi_scale_graphs(points, self.multi_scale_k)
        graph = graphs[self.max_scale_index]
        g1 = torch.cat([conv(points, g) for conv, g in zip(self.feat_conv1_list, graphs)], dim=-1)
        g2 = self.feat_conv2(g1, graph)
        g3 = self.feat_conv3(g2, graph)
        features = torch.cat(
            [g.transpose(1, 2).contiguous() for g in (g1, g2, g3)], dim=1
        )
        return self.conv8(self.dropout(self.conv7(features)))
