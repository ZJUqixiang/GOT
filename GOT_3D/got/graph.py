import torch


class ParGraph:
    """A directed KNN graph with nine edge features.

    Features are locally scaled xyz offsets and distance, log spread,
    linearity, planarity, scattering, and log local scale.
    """

    def __init__(self, edges, edge_feats, k_neighbors, edge_scale):
        self.edges = edges
        self.edge_feats = edge_feats
        self.k_neighbors = k_neighbors
        self.edge_scale = edge_scale

    @staticmethod
    def _compute_edge_features(pcloud, neighbors_flat, effective_nb_neighbors, size_batch, nb_points):
        """Compute normalized offsets, radii, and local shape descriptors."""
        idx = torch.arange(nb_points, device=pcloud.device).long()
        idx = torch.repeat_interleave(idx, effective_nb_neighbors)

        neighbors_exp = neighbors_flat.unsqueeze(-1).expand(-1, -1, 3)
        neighbor_coords = torch.gather(pcloud, 1, neighbors_exp)
        center_coords = pcloud[:, idx, :]
        edge_feats = (neighbor_coords - center_coords).reshape(-1, 3)

        ef_g = edge_feats.view(size_batch * nb_points, effective_nb_neighbors, 3)
        ef_nn = ef_g[:, 1:, :]
        nn_count = ef_nn.shape[1]
        if nn_count <= 0:
            local_scale = torch.ones(
                size_batch * nb_points, device=pcloud.device, dtype=pcloud.dtype)
        else:
            local_scale = torch.norm(ef_nn[:, -1, :], p=2, dim=-1).clamp(min=1e-8)

        local_scale_edges = local_scale.view(-1, 1, 1).expand(
            -1, effective_nb_neighbors, -1).reshape(-1, 1)

        edge_feats_norm = edge_feats / local_scale_edges
        feat_r_norm = torch.norm(edge_feats_norm, p=2, dim=-1, keepdim=True)

        ef_g_norm = edge_feats_norm.view(size_batch * nb_points, effective_nb_neighbors, 3)
        ef_nn_norm = ef_g_norm[:, 1:, :]

        cov = torch.bmm(ef_nn_norm.transpose(1, 2), ef_nn_norm) / max(nn_count, 1)
        eig = torch.linalg.eigvalsh(cov).clamp(min=0.0)
        l3, l2, l1 = eig[:, 0], eig[:, 1], eig[:, 2]
        den = l1.clamp(min=1e-8)

        spread = torch.log((l1 + l2 + l3).clamp(min=1e-8))
        linearity = (l1 - l2) / den
        planarity = (l2 - l3) / den
        scattering = l3 / den
        scale_feat = torch.log(local_scale)

        geom_feat = torch.stack(
            [spread, linearity, planarity, scattering, scale_feat], dim=-1)
        geom_center = geom_feat.unsqueeze(1).expand(
            -1, effective_nb_neighbors, -1).reshape(-1, 5)

        edge_feats_en = torch.cat((edge_feats_norm, feat_r_norm, geom_center), dim=-1)

        return edge_feats_en, local_scale_edges

    @staticmethod
    def construct_multi_scale_graphs(pcloud, k_list):
        """Build all spatial scales using one pairwise distance matrix."""
        if pcloud.shape[-1] != 3:
            raise ValueError(f"ParGraph expects 3D point clouds, got shape {pcloud.shape}")

        nb_points = pcloud.shape[1]
        size_batch = pcloud.shape[0]

        with torch.no_grad():
            distance_matrix = torch.cdist(pcloud, pcloud, p=2).square_()
            # Force the self-edge to sort before coincident points.
            diag_idx = torch.arange(nb_points, device=pcloud.device)
            distance_matrix[:, diag_idx, diag_idx] = -1.0
            max_k = min(max(k_list) + 1, nb_points)
            neighbors_all = torch.topk(
                distance_matrix, k=max_k, dim=-1,
                largest=False, sorted=True).indices

        batch_offsets = torch.arange(
            size_batch, device=neighbors_all.device, dtype=neighbors_all.dtype
        ).view(-1, 1) * nb_points
        graphs = []
        for k in k_list:
            effective_k = min(k + 1, nb_points)
            neighbors_k = neighbors_all[..., :effective_k]
            neighbors_flat = neighbors_k.reshape(size_batch, -1)

            edge_feats_en, edge_scale = ParGraph._compute_edge_features(
                pcloud, neighbors_flat, effective_k, size_batch, nb_points)

            neighbors_flat = neighbors_flat + batch_offsets

            graphs.append(ParGraph(
                neighbors_flat.view(-1), edge_feats_en, effective_k,
                edge_scale=edge_scale,
            ))

        return graphs
