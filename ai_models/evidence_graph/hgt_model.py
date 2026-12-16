import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_models.evidence_graph.clinical_schema import (
    ClinicalEvidenceGraph,
    ClinicalNodeType,
    ClinicalRelationType,
)
from ai_models.evidence_graph.rgcn_model import ClinicalRGCN


class HGTLayer(nn.Module):
    """
    Heterogeneous Graph Transformer (HGT) layer with node-type-specific K/Q/V
    projections, edge-type-specific attention & message matrices, and multi-head
    heterogeneous attention.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_node_types: int,
        num_edge_types: int,
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.k_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.q_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.v_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])
        self.a_linears = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_node_types)])

        self.edge_att = nn.Parameter(torch.empty(num_edge_types, num_heads, self.head_dim, self.head_dim))
        self.edge_msg = nn.Parameter(torch.empty(num_edge_types, num_heads, self.head_dim, self.head_dim))
        self.rel_prior = nn.Parameter(torch.ones(num_edge_types, num_heads))
        nn.init.xavier_uniform_(self.edge_att)
        nn.init.xavier_uniform_(self.edge_msg)

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        type_ids: torch.Tensor,
        edge_index: torch.Tensor,
        edge_types: torch.Tensor,
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        if edge_index.numel() == 0:
            return self.norm(x)

        q = torch.zeros_like(x)
        k = torch.zeros_like(x)
        v = torch.zeros_like(x)
        for nt_idx in range(len(self.q_linears)):
            mask = type_ids == nt_idx
            if mask.any():
                q[mask] = self.q_linears[nt_idx](x[mask])
                k[mask] = self.k_linears[nt_idx](x[mask])
                v[mask] = self.v_linears[nt_idx](x[mask])

        src, dst = edge_index[0], edge_index[1]
        num_edges = src.size(0)

        q_dst = q[dst].view(num_edges, self.num_heads, self.head_dim)
        k_src = k[src].view(num_edges, self.num_heads, self.head_dim)
        v_src = v[src].view(num_edges, self.num_heads, self.head_dim)

        w_att = self.edge_att[edge_types]  # [E, H, D, D]
        w_msg = self.edge_msg[edge_types]  # [E, H, D, D]
        priors = self.rel_prior[edge_types]  # [E, H]

        k_proj = torch.einsum("ehd,ehdf->ehf", k_src, w_att)
        att_logits = (q_dst * k_proj).sum(dim=-1) * priors / math.sqrt(self.head_dim)  # [E, H]

        # Per-target-node softmax over incoming edges
        att_weights = torch.zeros_like(att_logits)
        for n in range(num_nodes):
            e_mask = dst == n
            if e_mask.any():
                att_weights[e_mask] = F.softmax(att_logits[e_mask], dim=0)

        msg = torch.einsum("ehd,ehdf->ehf", v_src, w_msg) * att_weights.unsqueeze(-1)
        agg = torch.zeros(num_nodes, self.num_heads, self.head_dim, device=x.device, dtype=x.dtype)
        agg.index_add_(0, dst, msg)
        agg_flat = agg.view(num_nodes, self.hidden_dim)

        out = torch.zeros_like(x)
        for nt_idx in range(len(self.a_linears)):
            mask = type_ids == nt_idx
            if mask.any():
                out[mask] = self.a_linears[nt_idx](agg_flat[mask])

        return self.norm(x + F.gelu(out))


class ClinicalHGT(nn.Module):
    """
    Heterogeneous Graph Transformer for ClinicalEvidenceGraph reasoning.
    """

    def __init__(
        self,
        in_features: int = 12,
        hidden_dim: int = 32,
        num_classes: int = 5,
        num_heads: int = 4,
        num_layers: int = 2,
        type_emb_dim: int = 8,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.type_emb_dim = type_emb_dim

        self.node_type_emb = nn.Embedding(len(ClinicalNodeType), type_emb_dim)
        self.input_proj = nn.Linear(in_features + type_emb_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [
                HGTLayer(
                    hidden_dim=hidden_dim,
                    num_node_types=len(ClinicalNodeType),
                    num_edge_types=len(ClinicalRelationType),
                    num_heads=num_heads,
                )
                for _ in range(num_layers)
            ]
        )
        self.grade_head = nn.Linear(hidden_dim, num_classes)
        self.referral_head = nn.Linear(hidden_dim, 1)
        self.uncertainty_head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def graph_to_tensors(
        graph: ClinicalEvidenceGraph,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x, type_ids, edge_index, edge_types, _ = ClinicalRGCN.graph_to_tensors(graph, device=device)
        return x, type_ids, edge_index, edge_types

    def forward(
        self,
        x: torch.Tensor,
        type_ids: torch.Tensor,
        edge_index: torch.Tensor,
        edge_types: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        h = F.gelu(self.input_proj(torch.cat([x, self.node_type_emb(type_ids)], dim=-1)))
        for layer in self.layers:
            h = layer(h, type_ids, edge_index, edge_types)
        graph_emb = h.mean(dim=0)
        return {
            "grade_logits": self.grade_head(graph_emb),
            "referral_prob": torch.sigmoid(self.referral_head(graph_emb)).squeeze(-1),
            "uncertainty": torch.sigmoid(self.uncertainty_head(graph_emb)).squeeze(-1),
            "node_embeddings": h,
        }

    def fit(
        self,
        graphs: list[ClinicalEvidenceGraph],
        labels: list[int],
        epochs: int = 10,
        lr: float = 1e-3,
        seed: int = 42,
    ) -> list[float]:
        torch.manual_seed(seed)
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        losses: list[float] = []
        self.train()
        for _ in range(epochs):
            epoch_loss = 0.0
            for graph, label in zip(graphs, labels):
                optimizer.zero_grad()
                x, type_ids, edge_index, edge_types = self.graph_to_tensors(graph)
                out = self.forward(x, type_ids, edge_index, edge_types)
                loss = F.cross_entropy(out["grade_logits"].unsqueeze(0), torch.tensor([label], dtype=torch.long))
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
            losses.append(epoch_loss / max(len(graphs), 1))
        return losses

    @torch.no_grad()
    def predict(self, graph: ClinicalEvidenceGraph) -> dict[str, Any]:
        self.eval()
        x, type_ids, edge_index, edge_types = self.graph_to_tensors(graph)
        out = self.forward(x, type_ids, edge_index, edge_types)
        probs = F.softmax(out["grade_logits"], dim=-1).tolist()
        pred = int(max(range(len(probs)), key=lambda i: probs[i]))
        return {
            "predicted_grade": pred,
            "probabilities": probs,
            "referral_probability": float(out["referral_prob"].item()),
            "uncertainty": float(out["uncertainty"].item()),
        }

    def save_checkpoint(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": {
                    "in_features": self.in_features,
                    "hidden_dim": self.hidden_dim,
                    "num_classes": self.num_classes,
                    "num_heads": self.num_heads,
                    "num_layers": self.num_layers,
                    "type_emb_dim": self.type_emb_dim,
                },
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "ClinicalHGT":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model
