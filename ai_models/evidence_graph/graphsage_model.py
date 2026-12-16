from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ai_models.evidence_graph.clinical_schema import ClinicalEvidenceGraph, ClinicalNodeType

NODE_TYPE_TO_IDX = {nt: idx for idx, nt in enumerate(ClinicalNodeType)}


class GraphSAGEConv(nn.Module):
    """
    GraphSAGE layer with neighborhood aggregation ('mean' or 'max_pool')
    concatenated with self-representation.
    """

    def __init__(self, in_dim: int, out_dim: int, aggregator: str = "mean") -> None:
        super().__init__()
        if aggregator not in {"mean", "max_pool"}:
            raise ValueError(f"Unsupported aggregator: {aggregator}")
        self.aggregator = aggregator
        self.pool_mlp = nn.Linear(in_dim, in_dim) if aggregator == "max_pool" else None
        self.linear = nn.Linear(in_dim * 2, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_nodes = x.size(0)
        if edge_index.numel() == 0:
            neigh = torch.zeros_like(x)
        else:
            src, dst = edge_index[0], edge_index[1]
            messages = x[src]
            if edge_weights is not None:
                messages = messages * edge_weights.unsqueeze(-1)

            if self.aggregator == "mean":
                neigh = torch.zeros_like(x)
                deg = torch.zeros(num_nodes, 1, device=x.device, dtype=x.dtype)
                neigh.index_add_(0, dst, messages)
                w = edge_weights.unsqueeze(-1) if edge_weights is not None else torch.ones(src.size(0), 1, device=x.device)
                deg.index_add_(0, dst, w)
                neigh = neigh / torch.clamp(deg, min=1e-6)
            else:
                pooled = F.relu(self.pool_mlp(messages))
                neigh = torch.full_like(x, float("-inf"))
                for i in range(dst.size(0)):
                    t = dst[i]
                    neigh[t] = torch.maximum(neigh[t], pooled[i])
                neigh = torch.where(torch.isinf(neigh), torch.zeros_like(neigh), neigh)

        combined = torch.cat([x, neigh], dim=-1)
        return F.gelu(self.norm(self.linear(combined)))


class ClinicalGraphSAGE(nn.Module):
    """
    Typed GraphSAGE model for ClinicalEvidenceGraph reasoning with training,
    inference, and checkpointing interfaces.
    """

    def __init__(
        self,
        in_features: int = 12,
        hidden_dim: int = 32,
        num_classes: int = 5,
        num_layers: int = 2,
        type_emb_dim: int = 8,
        aggregator: str = "mean",
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.num_layers = num_layers
        self.type_emb_dim = type_emb_dim
        self.aggregator = aggregator

        self.type_emb = nn.Embedding(len(ClinicalNodeType), type_emb_dim)
        self.input_proj = nn.Linear(in_features + type_emb_dim, hidden_dim)
        self.convs = nn.ModuleList([GraphSAGEConv(hidden_dim, hidden_dim, aggregator=aggregator) for _ in range(num_layers)])

        self.grade_head = nn.Linear(hidden_dim, num_classes)
        self.referral_head = nn.Linear(hidden_dim, 1)
        self.uncertainty_head = nn.Linear(hidden_dim, 1)

    @staticmethod
    def graph_to_tensors(
        graph: ClinicalEvidenceGraph,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.tensor([n.features for n in graph.nodes], dtype=torch.float32, device=device)
        type_ids = torch.tensor(
            [NODE_TYPE_TO_IDX[n.node_type] for n in graph.nodes],
            dtype=torch.long,
            device=device,
        )
        idx_map = {n.node_id: i for i, n in enumerate(graph.nodes)}
        src_list, dst_list, w_list = [], [], []
        for e in graph.edges:
            if e.source in idx_map and e.target in idx_map:
                src_list.append(idx_map[e.source])
                dst_list.append(idx_map[e.target])
                w_list.append(float(e.weight))
        if src_list:
            edge_index = torch.tensor([src_list, dst_list], dtype=torch.long, device=device)
            edge_weights = torch.tensor(w_list, dtype=torch.float32, device=device)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long, device=device)
            edge_weights = torch.zeros((0,), dtype=torch.float32, device=device)
        return x, type_ids, edge_index, edge_weights

    def forward(
        self,
        x: torch.Tensor,
        type_ids: torch.Tensor,
        edge_index: torch.Tensor,
        edge_weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        h = F.gelu(self.input_proj(torch.cat([x, self.type_emb(type_ids)], dim=-1)))
        for conv in self.convs:
            h = h + conv(h, edge_index, edge_weights)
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
                x, type_ids, edge_index, edge_weights = self.graph_to_tensors(graph)
                out = self.forward(x, type_ids, edge_index, edge_weights)
                loss = F.cross_entropy(out["grade_logits"].unsqueeze(0), torch.tensor([label], dtype=torch.long))
                loss.backward()
                optimizer.step()
                epoch_loss += float(loss.item())
            losses.append(epoch_loss / max(len(graphs), 1))
        return losses

    @torch.no_grad()
    def predict(self, graph: ClinicalEvidenceGraph) -> dict[str, Any]:
        self.eval()
        x, type_ids, edge_index, edge_weights = self.graph_to_tensors(graph)
        out = self.forward(x, type_ids, edge_index, edge_weights)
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
                    "num_layers": self.num_layers,
                    "type_emb_dim": self.type_emb_dim,
                    "aggregator": self.aggregator,
                },
                "state_dict": self.state_dict(),
            },
            path,
        )

    @classmethod
    def load_checkpoint(cls, path: str | Path) -> "ClinicalGraphSAGE":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(**ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        return model
