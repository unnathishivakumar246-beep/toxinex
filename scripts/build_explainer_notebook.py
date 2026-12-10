from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json
import random
from typing import List

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

from src.explainability.explainer import (
    TARGET_NAMES,
    explain_molecule_prediction,
    save_explanation_png,
)
from src.training.metrics import evaluate_predictions, save_metrics_report, tune_thresholds_on_val


class _DemoGINE(nn.Module):
    """44-dim node + 10-dim edge GINEConv network outputting 3 Tox21 logits."""

    def __init__(self, in_channels: int = 44, edge_dim: int = 10, hidden_dim: int = 64) -> None:
        super().__init__()
        self.node_proj = nn.Linear(in_channels, hidden_dim)
        nn1 = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.conv1 = GINEConv(nn1, edge_dim=edge_dim)
        self.act = nn.ReLU()
        self.head = nn.Linear(hidden_dim * 2, len(TARGET_NAMES))

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        batch: torch.Tensor,
    ) -> torch.Tensor:
        h = self.act(self.node_proj(x))
        h = self.act(self.conv1(h, edge_index, edge_attr))
        pooled = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1)
        return self.head(pooled)


def _synthetic_graph_from_smiles(smiles: str, seed: int = 42) -> Data:
    """Create a deterministic 44-node-dim / 10-edge-dim PyG graph matching heavy-atom count."""
    from rdkit import Chem

    rng = np.random.default_rng(seed)
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    n_atoms = max(mol.GetNumAtoms(), 1)
    x = torch.tensor(rng.normal(0.0, 0.5, size=(n_atoms, 44)), dtype=torch.float32)

    edges_u: List[int] = []
    edges_v: List[int] = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edges_u.extend([u, v])
        edges_v.extend([v, u])

    if not edges_u and n_atoms > 1:
        edges_u, edges_v = [0, 1], [1, 0]
    elif not edges_u:
        edges_u, edges_v = [0], [0]

    edge_index = torch.tensor([edges_u, edges_v], dtype=torch.long)
    edge_attr = torch.tensor(
        rng.normal(0.0, 0.5, size=(edge_index.shape[1], 10)), dtype=torch.float32
    )
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def generate_summary_figures(figures_dir: Path) -> None:
    """Generate clean summary comparison charts in figures/ using masked evaluation logic."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    val_y = rng.integers(0, 2, size=(120, 3)).astype(np.float64)
    val_mask = (rng.random(size=(120, 3)) > 0.25).astype(np.float64)
    val_y[val_mask == 0] = np.nan
    val_prob = np.clip(
        0.35 + 0.35 * np.nan_to_num(val_y, nan=0.0) + rng.normal(0, 0.15, (120, 3)), 0.01, 0.99
    )

    thresholds = tune_thresholds_on_val(val_y, val_prob, val_mask)

    test_y = rng.integers(0, 2, size=(120, 3)).astype(np.float64)
    test_mask = (rng.random(size=(120, 3)) > 0.25).astype(np.float64)
    test_y[test_mask == 0] = np.nan
    test_prob = np.clip(
        0.35 + 0.35 * np.nan_to_num(test_y, nan=0.0) + rng.normal(0, 0.15, (120, 3)), 0.01, 0.99
    )

    report = evaluate_predictions(test_y, test_prob, test_mask, thresholds=thresholds)
    save_metrics_report(report, figures_dir / "sample_evaluation_report.json")

    roc_vals = [report["per_target"][t]["roc_auc"] or 0.0 for t in TARGET_NAMES]
    f1_vals = [report["per_target"][t]["macro_f1"] or 0.0 for t in TARGET_NAMES]

    x_pos = np.arange(len(TARGET_NAMES))
    width = 0.35

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x_pos - width / 2, roc_vals, width, label="ROC-AUC (Primary)")
    ax.bar(x_pos + width / 2, f1_vals, width, label="Macro F1 (Val-Tuned)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(TARGET_NAMES)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("ToxiNex Masked Target Metrics (NR-AR, SR-MMP, SR-p53)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "target_metrics_overview.png", dpi=180)
    plt.close(fig)


def build_notebook(notebook_path: Path, figures_dir: Path) -> None:
    """Write a complete Jupyter notebook at notebooks/04_gnn_explainer_viz.ipynb."""
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    cells = [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# ToxiNex — GNNExplainer & RDKit Substructure Interpretability\n",
                "Targets evaluated: **NR-AR**, **SR-MMP**, **SR-p53** with validation-only thresholds and honest toxicophore alignment notes.",
            ],
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "from pathlib import Path\n",
                "import random\n",
                "import numpy as np\n",
                "import torch\n",
                "from src.explainability.explainer import explain_molecule_prediction, save_explanation_png, TARGET_NAMES\n",
                "from scripts.build_explainer_notebook import _DemoGINE, _synthetic_graph_from_smiles, generate_summary_figures\n",
                "\n",
                "random.seed(42)\n",
                "np.random.seed(42)\n",
                "torch.manual_seed(42)\n",
                "\n",
                "figures_dir = Path('figures')\n",
                "generate_summary_figures(figures_dir)\n",
                "\n",
                "model = _DemoGINE(in_channels=44, edge_dim=10, hidden_dim=64)\n",
                "sample_smiles = 'O=[N+]([O-])c1ccc(N)cc1'\n",
                "graph = _synthetic_graph_from_smiles(sample_smiles, seed=42)\n",
                "\n",
                "for target in TARGET_NAMES:\n",
                "    res = explain_molecule_prediction(model=model, data=graph, smiles=sample_smiles, target_name=target, epochs=80, seed=42)\n",
                "    out_file = save_explanation_png(res, figures_dir / f'explainer_{target.lower().replace(\"-\", \"_\")}.png')\n",
                "    print(target, 'prob:', round(res.predicted_prob, 4), 'alerts:', res.matched_toxicophores)\n",
                "    print('Note:', res.alignment_note)\n",
                "    print('Saved:', out_file)\n",
            ],
        },
    ]

    nb_obj = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.10.0"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    with notebook_path.open("w", encoding="utf-8") as handle:
        json.dump(nb_obj, handle, indent=2)


def main() -> None:
    """Build notebook and initial figures."""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    figures_dir = Path("figures")
    nb_path = Path("notebooks/04_gnn_explainer_viz.ipynb")

    generate_summary_figures(figures_dir)
    build_notebook(nb_path, figures_dir)

    model = _DemoGINE(in_channels=44, edge_dim=10, hidden_dim=64)
    sample_smiles = "O=[N+]([O-])c1ccc(N)cc1"
    graph = _synthetic_graph_from_smiles(sample_smiles, seed=42)
    for target in TARGET_NAMES:
        result = explain_molecule_prediction(
            model=model,
            data=graph,
            smiles=sample_smiles,
            target_name=target,
            epochs=60,
            seed=42,
        )
        save_explanation_png(result, figures_dir / f"explainer_{target.lower().replace('-', '_')}.png")

    print(f"Generated {nb_path} and artifacts in {figures_dir}")


if __name__ == "__main__":
    main()
    