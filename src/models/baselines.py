"""2048-bit Morgan (ECFP4) tabular baselines for ToxiNex (NR-AR, SR-MMP, SR-p53)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

RDLogger.DisableLog("rdApp.*")

TARGET_NAMES: List[str] = ["NR-AR", "SR-MMP", "SR-p53"]
DEFAULT_SEED: int = 42


@dataclass(frozen=True)
class BaselineConfig:
    """Configuration for ECFP4 featurization and tabular classifiers."""

    radius: int = 2
    n_bits: int = 2048
    seed: int = DEFAULT_SEED
    rf_n_estimators: int = 300
    rf_max_depth: Optional[int] = None
    xgb_n_estimators: int = 300
    xgb_learning_rate: float = 0.05
    xgb_max_depth: int = 6
    mlp_hidden_dims: Tuple[int, int, int] = (512, 256, 128)
    mlp_max_iter: int = 60
    threshold_grid_steps: int = 99


def smiles_to_ecfp4(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    """Convert a SMILES string into a float32 Morgan/ECFP4 bit vector of shape (n_bits,)."""
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError(f"Invalid SMILES input: {smiles!r}")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"RDKit failed to parse SMILES: {smiles!r}")
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.float32)
    Chem.DataStructs.ConvertToNumpyArray(fp, arr)
    if arr.shape != (n_bits,) or not np.isfinite(arr).all():
        raise RuntimeError(f"Invalid fingerprint generated for SMILES: {smiles!r}")
    return arr


def build_ecfp4_matrix(
    smiles_list: List[str],
    radius: int = 2,
    n_bits: int = 2048,
) -> np.ndarray:
    """Build a (N, n_bits) float32 ECFP4 matrix for a list of SMILES strings."""
    if not smiles_list:
        raise ValueError("smiles_list cannot be empty.")
    rows = [smiles_to_ecfp4(smi, radius=radius, n_bits=n_bits) for smi in smiles_list]
    matrix = np.vstack(rows).astype(np.float32)
    expected_shape = (len(smiles_list), n_bits)
    if matrix.shape != expected_shape:
        raise RuntimeError(f"Expected matrix shape {expected_shape}, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise RuntimeError("Non-finite values found in ECFP4 feature matrix.")
    return matrix


def extract_smiles_and_labels(graphs: List[Any]) -> Tuple[List[str], np.ndarray]:
    """Extract canonical/stored SMILES and (N, 3) float32 label array (with NaNs preserved)."""
    if not graphs:
        raise ValueError("Loaded PyG graphs list is empty.")

    smiles_list: List[str] = []
    label_rows: List[np.ndarray] = []

    for idx, data in enumerate(graphs):
        smi = getattr(data, "smiles", None)
        if not smi:
            raise ValueError(f"Graph at index {idx} is missing a valid 'smiles' attribute.")
        smiles_list.append(str(smi))

        y_attr = getattr(data, "y", None)
        if y_attr is None:
            raise ValueError(f"Graph at index {idx} is missing 'y' labels.")

        y_np = y_attr.detach().cpu().numpy().astype(np.float32).reshape(-1)
        if y_np.shape[0] < len(TARGET_NAMES):
            raise ValueError(
                f"Graph {idx} has {y_np.shape[0]} targets; expected at least {len(TARGET_NAMES)}."
            )
        label_rows.append(y_np[: len(TARGET_NAMES)])

    labels = np.vstack(label_rows).astype(np.float32)
    if labels.shape != (len(graphs), len(TARGET_NAMES)):
        raise RuntimeError(
            f"Unexpected label shape {labels.shape}; expected {(len(graphs), len(TARGET_NAMES))}."
        )
    return smiles_list, labels


def load_split_indices(split_path: Path, num_graphs: int) -> Dict[str, np.ndarray]:
    """Load and validate frozen train/val/test split indices from JSON."""
    if not split_path.exists():
        raise FileNotFoundError(f"Split file not found: {split_path}")

    with split_path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    splits_obj = payload.get("splits", payload)
    result: Dict[str, np.ndarray] = {}
    seen: List[int] = []

    for key in ("train", "val", "test"):
        if key not in splits_obj:
            raise KeyError(f"Missing '{key}' split in {split_path}")
        arr = np.asarray(splits_obj[key], dtype=np.int64).reshape(-1)
        if arr.size == 0:
            raise ValueError(f"Split '{key}' in {split_path} is empty.")
        if np.any(arr < 0) or np.any(arr >= num_graphs):
            raise IndexError(f"Split '{key}' contains out-of-range index for N={num_graphs}.")
        result[key] = arr
        seen.extend(arr.tolist())

    if len(set(seen)) != len(seen):
        raise ValueError(f"Duplicate indices detected across train/val/test in {split_path}.")

    return result


def tune_threshold_on_val(y_true: np.ndarray, y_prob: np.ndarray, steps: int = 99) -> float:
    """Select decision threshold maximizing Macro/binary F1 strictly on validation predictions."""
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_t = y_true[mask].astype(np.int32)
    y_p = y_prob[mask].astype(np.float64)

    if y_t.size == 0 or np.unique(y_t).size < 2:
        return 0.5

    thresholds = np.linspace(0.05, 0.95, num=max(steps, 10))
    best_th = 0.5
    best_f1 = -1.0

    for th in thresholds:
        preds = (y_p >= th).astype(np.int32)
        score = float(f1_score(y_t, preds, average="macro", zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_th = float(th)

    return best_th


def compute_binary_target_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> Dict[str, Optional[float]]:
    """Compute ROC-AUC, PR-AUC, and F1 on finite (non-NaN) entries for one target."""
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_t = y_true[mask].astype(np.int32)
    y_p = y_prob[mask].astype(np.float64)

    if y_t.size == 0 or np.unique(y_t).size < 2:
        return {
            "roc_auc": None,
            "pr_auc": None,
            "macro_f1": None,
            "threshold": float(threshold),
            "n_valid": int(y_t.size),
        }

    preds = (y_p >= threshold).astype(np.int32)
    return {
        "roc_auc": float(roc_auc_score(y_t, y_p)),
        "pr_auc": float(average_precision_score(y_t, y_p)),
        "macro_f1": float(f1_score(y_t, preds, average="macro", zero_division=0)),
        "threshold": float(threshold),
        "n_valid": int(y_t.size),
    }


def _create_estimator(model_name: str, cfg: BaselineConfig, pos_weight: float) -> Any:
    """Instantiate a tabular classifier for a single binary target."""
    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=cfg.rf_n_estimators,
            max_depth=cfg.rf_max_depth,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=cfg.seed,
        )
    if model_name == "xgboost":
        safe_pos_weight = float(np.clip(pos_weight, 0.2, 25.0))
        return XGBClassifier(
            n_estimators=cfg.xgb_n_estimators,
            learning_rate=cfg.xgb_learning_rate,
            max_depth=cfg.xgb_max_depth,
            scale_pos_weight=safe_pos_weight,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            n_jobs=4,
            random_state=cfg.seed,
        )
    if model_name == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=cfg.mlp_hidden_dims,
            activation="relu",
            alpha=1e-4,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=cfg.mlp_max_iter,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            random_state=cfg.seed,
        )
    raise ValueError(f"Unsupported tabular baseline model: {model_name!r}")


def evaluate_tabular_model_on_split(
    model_name: str,
    X: np.ndarray,
    Y: np.ndarray,
    split_indices: Dict[str, np.ndarray],
    cfg: BaselineConfig,
    target_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Train per-target binary classifiers on train split, tune thresholds on val, evaluate test."""
    targets = target_names if target_names is not None else TARGET_NAMES
    n_targets = len(targets)

    tr_idx = split_indices["train"]
    va_idx = split_indices["val"]
    te_idx = split_indices["test"]

    X_tr, Y_tr = X[tr_idx], Y[tr_idx]
    X_va, Y_va = X[va_idx], Y[va_idx]
    X_te, Y_te = X[te_idx], Y[te_idx]

    val_probs = np.full((X_va.shape[0], n_targets), np.nan, dtype=np.float64)
    test_probs = np.full((X_te.shape[0], n_targets), np.nan, dtype=np.float64)

    per_target_val: Dict[str, Dict[str, Optional[float]]] = {}
    per_target_test: Dict[str, Dict[str, Optional[float]]] = {}

    for t_idx, t_name in enumerate(targets):
        tr_valid = np.isfinite(Y_tr[:, t_idx])
        x_t_tr = X_tr[tr_valid]
        y_t_tr = Y_tr[tr_valid, t_idx].astype(np.int32)

        if y_t_tr.size == 0 or np.unique(y_t_tr).size < 2:
            raise ValueError(f"Target '{t_name}' lacks both classes in training split.")

        n_pos = float(np.sum(y_t_tr == 1))
        n_neg = float(np.sum(y_t_tr == 0))
        pos_weight = n_neg / max(n_pos, 1.0)

        clf = _create_estimator(model_name, cfg, pos_weight=pos_weight)
        clf.fit(x_t_tr, y_t_tr)

        va_p = clf.predict_proba(X_va)[:, 1].astype(np.float64)
        te_p = clf.predict_proba(X_te)[:, 1].astype(np.float64)

        val_probs[:, t_idx] = va_p
        test_probs[:, t_idx] = te_p

        best_th = tune_threshold_on_val(Y_va[:, t_idx], va_p, steps=cfg.threshold_grid_steps)
        per_target_val[t_name] = compute_binary_target_metrics(Y_va[:, t_idx], va_p, best_th)
        per_target_test[t_name] = compute_binary_target_metrics(Y_te[:, t_idx], te_p, best_th)

    def _mean_metric(metrics_map: Dict[str, Dict[str, Optional[float]]], key: str) -> Optional[float]:
        vals = [m[key] for m in metrics_map.values() if m.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    return {
        "model": model_name,
        "val_summary": {
            "mean_roc_auc": _mean_metric(per_target_val, "roc_auc"),
            "mean_pr_auc": _mean_metric(per_target_val, "pr_auc"),
            "mean_macro_f1": _mean_metric(per_target_val, "macro_f1"),
        },
        "test_summary": {
            "mean_roc_auc": _mean_metric(per_target_test, "roc_auc"),
            "mean_pr_auc": _mean_metric(per_target_test, "pr_auc"),
            "mean_macro_f1": _mean_metric(per_target_test, "macro_f1"),
        },
        "per_target_val": per_target_val,
        "per_target_test": per_target_test,
        "val_probs": val_probs,
        "test_probs": test_probs,
    }


def save_baseline_report(report: Dict[str, Any], output_path: Path) -> None:
    """Write JSON-serializable baseline results to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        k: v for k, v in report.items() if k not in {"val_probs", "test_probs"}
    }
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)