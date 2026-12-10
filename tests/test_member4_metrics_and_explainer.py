"""Unit tests for Member 4 metrics masking, val threshold tuning, and GNNExplainer."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

from src.explainability.explainer import TARGET_NAMES, explain_molecule_prediction
from src.training.metrics import evaluate_predictions, tune_thresholds_on_val


class _TinyGINE(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(44, 16)
        mlp = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16))
        self.conv = GINEConv(mlp, edge_dim=10)
        self.head = nn.Linear(32, len(TARGET_NAMES))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        h = torch.relu(self.proj(x))
        h = torch.relu(self.conv(h, edge_index, edge_attr))
        pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
        return self.head(pooled)


def test_masked_evaluation_and_val_threshold_tuning() -> None:
    """Verify NaN masking and threshold tuning on validation predictions."""
    y_val = np.array(
        [
            [1.0, np.nan, 0.0],
            [0.0, 1.0, 1.0],
            [1.0, 0.0, np.nan],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    mask_val = (~np.isnan(y_val)).astype(np.float64)
    prob_val = np.array(
        [
            [0.85, 0.50, 0.20],
            [0.30, 0.78, 0.72],
            [0.90, 0.25, 0.50],
            [0.20, 0.65, 0.35],
            [0.75, 0.40, 0.80],
            [0.15, 0.20, 0.25],
        ],
        dtype=np.float64,
    )

    thresholds = tune_thresholds_on_val(y_val, prob_val, mask_val)
    assert set(thresholds.keys()) == set(TARGET_NAMES)

    report = evaluate_predictions(y_val, prob_val, mask_val, thresholds=thresholds)
    assert report["mean_roc_auc"] is not None
    assert 0.0 <= float(report["mean_roc_auc"]) <= 1.0
    assert report["valid_counts"]["NR-AR"] == 6
    assert report["valid_counts"]["SR-MMP"] == 5
    assert report["valid_counts"]["SR-p53"] == 5


def test_gnn_explainer_end_to_end() -> None:
    """Verify GNNExplainer runs on a 3-atom / 44-node-dim / 10-edge-dim molecule graph for CCO."""
    torch.manual_seed(42)
    x = torch.randn((3, 44), dtype=torch.float32)
    edge_index = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long)
    edge_attr = torch.randn((edge_index.shape[1], 10), dtype=torch.float32)
    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)

    model = _TinyGINE()
    result = explain_molecule_prediction(
        model=model,
        data=data,
        smiles="CCO",
        target_name="SR-MMP",
        epochs=25,
        top_k_atoms=3,
        seed=42,
    )
    assert result.node_importance.shape == (3,)
    assert result.edge_importance.shape == (4,)
    assert 0.0 <= result.predicted_prob <= 1.0
    assert len(result.svg_or_png_bytes) > 100