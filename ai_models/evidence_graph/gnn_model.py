import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_models.evidence_graph.schema import EvidenceGraph


class GraphAttentionLayer(nn.Module):
    """
    Pure-PyTorch weighted Graph Attention message-passing layer.
    Supports directed edge weights without requiring PyTorch Geometric or DGL.
    """

    def __init__(self, in_features: int, out_features: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.proj = nn.Linear(in_features, out_features, bias=False)
        self.attn_src = nn.Linear(out_features, 1, bias=False)
        self.attn_dst = nn.Linear(out_features, 1, bias=False)
        self.norm = nn.LayerNorm(out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, adj_weights: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Node feature matrix [N, in_features]
            adj_weights: Weighted adjacency matrix [N, N] (including self-loops)
        Returns:
            updated_x: [N, out_features]
            attn_probs: [N, N] attention weights
        """
        h = self.proj(x)
        src_scores = self.attn_src(h)  # [N, 1]
        dst_scores = self.attn_dst(h).transpose(0, 1)  # [1, N]
        e = F.leaky_relu(src_scores + dst_scores, negative_slope=0.2)

        # Incorporate edge weights and mask disconnected pairs
        mask = adj_weights > 0
        e = e + torch.log(torch.clamp(adj_weights, min=1e-6))
        e = e.masked_fill(~mask, float("-inf"))

        attn_probs = F.softmax(e, dim=-1)
        attn_probs = torch.nan_to_num(attn_probs, nan=0.0)
        out = torch.matmul(self.dropout(attn_probs), h)
        out = F.gelu(self.norm(out))
        return out, attn_probs


class EvidenceGNN(nn.Module):
    """
    2-layer Graph Attention Network for multi-stage retinal evidence reasoning.
    Produces DR severity logits, referral probability, uncertainty estimate, and
    node-level attention attributions.
    """

    def __init__(self, in_features: int = 12, hidden_dim: int = 32, num_classes: int = 5) -> None:
        super().__init__()
        self.gat1 = GraphAttentionLayer(in_features, hidden_dim)
        self.gat2 = GraphAttentionLayer(hidden_dim, hidden_dim)
        self.readout_gate = nn.Linear(hidden_dim, 1)

        self.grade_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_classes),
        )
        self.referral_head = nn.Linear(hidden_dim, 1)
        self.uncertainty_head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def graph_to_tensors(graph: EvidenceGraph, device: torch.device | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        n = len(graph.nodes)
        x = torch.tensor([node.features for node in graph.nodes], dtype=torch.float32, device=device)
        adj = torch.eye(n, dtype=torch.float32, device=device)
        idx_map = graph.node_index_map()
        for edge in graph.edges:
            if edge.source in idx_map and edge.target in idx_map:
                s, t = idx_map[edge.source], idx_map[edge.target]
                adj[t, s] = max(adj[t, s].item(), float(edge.weight))
        return x, adj

    def forward(self, x: torch.Tensor, adj_weights: torch.Tensor) -> dict[str, torch.Tensor]:
        h1, _ = self.gat1(x, adj_weights)
        h2, _ = self.gat2(h1, adj_weights)
        h = h1 + h2

        node_scores = self.readout_gate(h).squeeze(-1)
        node_weights = F.softmax(node_scores, dim=0)
        graph_emb = torch.sum(h * node_weights.unsqueeze(-1), dim=0)

        grade_logits = self.grade_head(graph_emb)
        referral_prob = torch.sigmoid(self.referral_head(graph_emb)).squeeze(-1)
        uncertainty = torch.sigmoid(self.uncertainty_head(graph_emb)).squeeze(-1)

        return {
            "grade_logits": grade_logits,
            "referral_prob": referral_prob,
            "uncertainty": uncertainty,
            "node_weights": node_weights,
            "graph_embedding": graph_emb,
        }
