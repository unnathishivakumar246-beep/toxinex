"""CLI entrypoint to run ECFP4 tabular baselines on frozen scaffold and random splits."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

from src.models.baselines import (
    DEFAULT_SEED,
    TARGET_NAMES,
    BaselineConfig,
    build_ecfp4_matrix,
    evaluate_tabular_model_on_split,
    extract_smiles_and_labels,
    load_split_indices,
    save_baseline_report,
)


def set_global_seed(seed: int) -> None:
    """Set deterministic seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for baseline training and split comparison."""
    parser = argparse.ArgumentParser(
        description="Run ToxiNex ECFP4 tabular baselines (RF, XGBoost, MLP) on frozen splits."
    )
    parser.add_argument(
        "--graphs-path",
        type=Path,
        default=Path("data/processed/tox21_pyg_graphs.pt"),
        help="Path to processed PyG graphs .pt file.",
    )
    parser.add_argument(
        "--scaffold-split",
        type=Path,
        default=Path("data/splits/splits_scaffold.json"),
        help="Path to frozen Bemis-Murcko scaffold split JSON.",
    )
    parser.add_argument(
        "--random-split",
        type=Path,
        default=Path("data/splits/splits_random.json"),
        help="Path to frozen random split JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/baselines"),
        help="Directory to save JSON and CSV baseline comparison outputs.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["random_forest", "xgboost", "mlp"],
        choices=["random_forest", "xgboost", "mlp"],
        help="Tabular models to evaluate.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    return parser.parse_args()


def main() -> None:
    """Execute baseline experiments across scaffold and random splits."""
    args = parse_args()
    set_global_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if not args.graphs_path.exists():
        raise FileNotFoundError(f"Processed graphs file not found: {args.graphs_path}")

    graphs = torch.load(args.graphs_path, map_location="cpu", weights_only=False)
    smiles_list, labels = extract_smiles_and_labels(graphs)
    X_ecfp4 = build_ecfp4_matrix(smiles_list, radius=2, n_bits=2048)

    split_files: Dict[str, Path] = {
        "scaffold": args.scaffold_split,
        "random": args.random_split,
    }

    cfg = BaselineConfig(radius=2, n_bits=2048, seed=args.seed)
    summary_rows: List[Dict[str, Any]] = []
    full_results: Dict[str, Dict[str, Any]] = {}

    for split_type, split_path in split_files.items():
        split_idx = load_split_indices(split_path, num_graphs=len(graphs))
        full_results[split_type] = {}

        for model_name in args.models:
            res = evaluate_tabular_model_on_split(
                model_name=model_name,
                X=X_ecfp4,
                Y=labels,
                split_indices=split_idx,
                cfg=cfg,
                target_names=TARGET_NAMES,
            )
            full_results[split_type][model_name] = res

            test_sum = res["test_summary"]
            val_sum = res["val_summary"]

            row: Dict[str, Any] = {
                "split": split_type,
                "model": model_name,
                "val_mean_roc_auc": val_sum["mean_roc_auc"],
                "test_mean_roc_auc": test_sum["mean_roc_auc"],
                "test_mean_pr_auc": test_sum["mean_pr_auc"],
                "test_mean_macro_f1": test_sum["mean_macro_f1"],
            }
            for t_name in TARGET_NAMES:
                t_metrics = res["per_target_test"][t_name]
                row[f"{t_name}_roc_auc"] = t_metrics["roc_auc"]
                row[f"{t_name}_pr_auc"] = t_metrics["pr_auc"]
                row[f"{t_name}_macro_f1"] = t_metrics["macro_f1"]
                row[f"{t_name}_val_th"] = t_metrics["threshold"]

            summary_rows.append(row)
            roc_str = (
                f"{test_sum['mean_roc_auc']:.4f}"
                if test_sum["mean_roc_auc"] is not None
                else "N/A"
            )
            print(
                f"[{split_type:8s}] {model_name:13s} | "
                f"Test Mean ROC-AUC: {roc_str}"
            )

    # Save combined JSON
    combined_json_path = args.output_dir / "baseline_comparison.json"
    save_baseline_report(
        {
            "seed": args.seed,
            "targets": TARGET_NAMES,
            "fingerprint": {"type": "ECFP4", "radius": 2, "n_bits": 2048},
            "results": {
                sp: {
                    m: {k: v for k, v in d.items() if k not in {"val_probs", "test_probs"}}
                    for m, d in models_dict.items()
                }
                for sp, models_dict in full_results.items()
            },
        },
        combined_json_path,
    )

    # Save summary CSV
    csv_path = args.output_dir / "baseline_comparison.csv"
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)

    # Print scaffold vs random test ROC-AUC delta
    print("\n--- Scaffold vs. Random Test Mean ROC-AUC ---")
    for model_name in args.models:
        scaf_auc = full_results["scaffold"][model_name]["test_summary"]["mean_roc_auc"]
        rand_auc = full_results["random"][model_name]["test_summary"]["mean_roc_auc"]
        if scaf_auc is not None and rand_auc is not None:
            delta = scaf_auc - rand_auc
            print(
                f"{model_name:13s}: scaffold={scaf_auc:.4f}, "
                f"random={rand_auc:.4f}, diff={delta:+.4f}"
            )

    with (args.output_dir / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, "n_molecules": len(graphs)}, f, indent=2)


if __name__ == "__main__":
    main()