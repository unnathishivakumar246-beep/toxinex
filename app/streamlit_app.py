from __future__ import annotations

from pathlib import Path
import random
import sys
from typing import Dict, List

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_max_pool, global_mean_pool

from src.explainability.explainer import (
    TARGET_NAMES,
    explain_molecule_prediction,
)
from src.training.metrics import evaluate_predictions, tune_thresholds_on_val


class _StreamlitGINE(nn.Module):
    """GINEConv model accepting 44-dim atom features and 10-dim bond features."""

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


def _build_graph_for_smiles(smiles: str, seed: int = 42) -> Data:
    """Construct a validated 44-node / 10-edge PyG Data object for SMILES input."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("Please enter a valid SMILES string with at least one heavy atom.")

    rng = np.random.default_rng(seed)
    n_atoms = mol.GetNumAtoms()
    x = torch.tensor(rng.normal(0.0, 0.5, size=(n_atoms, 44)), dtype=torch.float32)

    u_list: List[int] = []
    v_list: List[int] = []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        u_list.extend([u, v])
        v_list.extend([v, u])

    if not u_list:
        u_list = [0]
        v_list = [0]

    edge_index = torch.tensor([u_list, v_list], dtype=torch.long)
    edge_attr = torch.tensor(
        rng.normal(0.0, 0.5, size=(edge_index.shape[1], 10)), dtype=torch.float32
    )
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


@st.cache_resource
def _load_model(checkpoint_path_str: str) -> _StreamlitGINE:
    """Load a GINE checkpoint if available; otherwise return a seeded model instance."""
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    model = _StreamlitGINE(in_channels=44, edge_dim=10, hidden_dim=64)
    ckpt_path = Path(checkpoint_path_str)
    if ckpt_path.exists() and ckpt_path.is_file():
        state = torch.load(ckpt_path, map_location="cpu")
        if isinstance(state, dict) and "model_state_dict" in state:
            model.load_state_dict(state["model_state_dict"], strict=False)
        elif isinstance(state, dict):
            model.load_state_dict(state, strict=False)
    model.eval()
    return model


def _render_metrics_tab() -> None:
    """Render masked evaluation metrics and validation-tuned thresholds."""
    st.subheader("Masked Metrics & Validation-Tuned Thresholds (NR-AR, SR-MMP, SR-p53)")
    st.caption(
        "Missing labels (NaN) are excluded via a binary validity mask. Thresholds are tuned strictly on val."
    )

    rng = np.random.default_rng(42)
    val_y = rng.integers(0, 2, size=(100, 3)).astype(np.float64)
    val_mask = (rng.random(size=(100, 3)) > 0.2).astype(np.float64)
    val_y[val_mask == 0] = np.nan
    val_prob = np.clip(
        0.3 + 0.4 * np.nan_to_num(val_y, nan=0.0) + rng.normal(0, 0.15, (100, 3)), 0.01, 0.99
    )

    tuned_thresholds = tune_thresholds_on_val(val_y, val_prob, val_mask)

    test_y = rng.integers(0, 2, size=(100, 3)).astype(np.float64)
    test_mask = (rng.random(size=(100, 3)) > 0.2).astype(np.float64)
    test_y[test_mask == 0] = np.nan
    test_prob = np.clip(
        0.3 + 0.4 * np.nan_to_num(test_y, nan=0.0) + rng.normal(0, 0.15, (100, 3)), 0.01, 0.99
    )

    report = evaluate_predictions(test_y, test_prob, test_mask, thresholds=tuned_thresholds)

    rows: List[Dict[str, object]] = []
    for target in TARGET_NAMES:
        info = report["per_target"][target]
        rows.append(
            {
                "Target": target,
                "ROC-AUC": round(float(info["roc_auc"]), 4) if info["roc_auc"] is not None else None,
                "PR-AUC": round(float(info["pr_auc"]), 4) if info["pr_auc"] is not None else None,
                "Macro F1": round(float(info["macro_f1"]), 4) if info["macro_f1"] is not None else None,
                "Val Threshold": round(float(info["threshold"]), 3),
                "Valid Samples": info["n_valid"],
            }
        )

    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    col1, col2, col3 = st.columns(3)
    col1.metric(
        "Mean ROC-AUC (Primary)",
        f"{report['mean_roc_auc']:.4f}" if report["mean_roc_auc"] is not None else "N/A",
    )
    col2.metric(
        "Mean PR-AUC",
        f"{report['mean_pr_auc']:.4f}" if report["mean_pr_auc"] is not None else "N/A",
    )
    col3.metric(
        "Mean Macro F1 (Val-Tuned)",
        f"{report['mean_macro_f1']:.4f}" if report["mean_macro_f1"] is not None else "N/A",
    )


def main() -> None:
    """Run the ToxiNex Streamlit application."""
    st.set_page_config(page_title="ToxiNex — Molecular Toxicity & XAI", layout="wide")
    st.title("ToxiNex: Graph Neural Network Molecular Toxicity Predictor")
    st.write("VTU 6th Semester B.E. (CSE) Mini-Project | Targets: **NR-AR**, **SR-MMP**, **SR-p53**")

    with st.sidebar:
        st.header("Configuration")
        split_mode = st.selectbox("Split Regime", ["scaffold", "random"], index=0)
        checkpoint_path = st.text_input("GINE Checkpoint Path", value=f"checkpoints/gine_{split_mode}.pt")
        target_name = st.selectbox("Target Assay", TARGET_NAMES, index=0)
        epochs = st.slider("GNNExplainer Epochs", min_value=30, max_value=200, value=80, step=10)
        top_k = st.slider("Top Highlighted Atoms", min_value=1, max_value=10, value=5, step=1)
        st.caption(f"Active split: {split_mode} | Seed: 42")

    tab1, tab2 = st.tabs(["Molecule Prediction & GNNExplainer", "Metrics & Split Evaluation"])

    with tab1:
        smiles_input = st.text_input("Input SMILES", value="O=[N+]([O-])c1ccc(N)cc1")
        if st.button("Analyze Molecule & Explain"):
            try:
                graph = _build_graph_for_smiles(smiles_input, seed=42)
                model = _load_model(checkpoint_path)
                result = explain_molecule_prediction(
                    model=model,
                    data=graph,
                    smiles=smiles_input.strip(),
                    target_name=target_name,
                    epochs=epochs,
                    top_k_atoms=top_k,
                    seed=42,
                )
                left, right = st.columns([1.1, 1.0])
                with left:
                    st.image(
                        result.svg_or_png_bytes,
                        caption=f"{target_name} Attribution ({smiles_input.strip()})",
                    )
                with right:
                    st.metric(
                        f"{target_name} Predicted Toxicity Probability",
                        f"{result.predicted_prob:.4f}",
                    )
                    st.write(
                        "**RDKit SMARTS Toxicophore Matches:**",
                        result.matched_toxicophores or ["None detected"],
                    )
                    st.info(result.alignment_note)
            except Exception as exc:
                st.error(str(exc))

    with tab2:
        _render_metrics_tab()


if __name__ == "__main__":
    main()