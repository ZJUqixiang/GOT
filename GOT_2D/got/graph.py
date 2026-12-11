from dataclasses import dataclass

import torch


@dataclass
class ParGraph:
    edges: torch.Tensor
    edge_feats: torch.Tensor
    k_neighbors: int
    edge_scale: torch.Tensor

    @staticmethod
    def _edge_features(points, neighbors, k):
        batch, count, _ = points.shape
        centers = torch.arange(count, device=points.device).repeat_interleave(k)
        neighbor_coords = points.gather(1, neighbors.unsqueeze(-1).expand(-1, -1, 2))
        offsets = (neighbor_coords - points[:, centers, :]).reshape(-1, 2)

        real_offsets = offsets.view(batch * count, k, 2)[:, 1:, :]
        if k > 1:
            local_scale = torch.norm(real_offsets[:, -1, :], p=2, dim=-1).clamp(min=1e-8)
        else:
            local_scale = points.new_ones(batch * count)
        edge_scale = local_scale.view(-1, 1, 1).expand(-1, k, -1).reshape(-1, 1)
        normalized = offsets / edge_scale
        radius = torch.norm(normalized, p=2, dim=-1, keepdim=True)

        neighborhood = normalized.view(batch * count, k, 2)[:, 1:, :]
        covariance = torch.bmm(neighborhood.transpose(1, 2), neighborhood) / max(k - 1, 1)
        a11, a12, a22 = covariance[:, 0, 0], covariance[:, 0, 1], covariance[:, 1, 1]
        # For a 2D covariance matrix, anisotropy is the eigenvalue gap divided by their sum.
        trace = a11 + a22
        discriminant = torch.sqrt(((a11 - a22).pow(2) + 4 * a12.pow(2)).clamp(min=0))
        spread = torch.log(trace.clamp(min=1e-8))
        anisotropy = discriminant / trace.clamp(min=1e-8)
        geometry = torch.stack((spread, anisotropy, torch.log(local_scale)), dim=-1)
        geometry = geometry.unsqueeze(1).expand(-1, k, -1).reshape(-1, 3)
        return torch.cat((normalized, radius, geometry), dim=-1), edge_scale

    @staticmethod
    def construct_multi_scale_graphs(points, multi_scale_k):
        """Build directed KNN graphs with self-loops and six geometric edge features."""
        batch, count, _ = points.shape
        with torch.no_grad():
            distances = torch.cdist(points, points, p=2).square_()
            diagonal = torch.arange(count, device=points.device)
            distances[:, diagonal, diagonal] = -1.0
            max_k = min(max(multi_scale_k) + 1, count)
            neighbors = torch.topk(distances, k=max_k, dim=-1, largest=False, sorted=True).indices
        del distances

        batch_offsets = torch.arange(batch, device=points.device).view(-1, 1) * count
        graphs = []
        for k in multi_scale_k:
            effective_k = min(k + 1, count)
            indices = neighbors[..., :effective_k].reshape(batch, -1)
            features, edge_scale = ParGraph._edge_features(points, indices, effective_k)
            edges = (indices + batch_offsets).reshape(-1)
            graphs.append(ParGraph(edges, features, effective_k, edge_scale))
        return graphs
