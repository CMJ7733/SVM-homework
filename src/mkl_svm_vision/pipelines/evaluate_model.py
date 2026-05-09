from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from mkl_svm_vision.cli import build_config_parser
from mkl_svm_vision.config import load_config
from mkl_svm_vision.models.evaluation import evaluate_model_bundle
from mkl_svm_vision.utils.io import ensure_dir, load_joblib, load_json, save_json
from mkl_svm_vision.utils.plotting import plot_baseline_scores, plot_confusion_matrix


def evaluate_saved_models(config: dict) -> dict:
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    embeddings = load_joblib(artifacts_dir / "embeddings" / "feature_bundle.joblib")
    training_summary = load_json(artifacts_dir / "reports" / "training_summary.json")

    split = str(config.get("evaluation", {}).get("split", "test"))
    split_payload = dict(embeddings["splits"][split])
    indices = training_summary.get("split_indices", {}).get(split)
    if indices:
        split_indices = np.array(indices, dtype=np.int64)
        split_payload["features"] = split_payload["features"][split_indices]
        split_payload["labels"] = split_payload["labels"][split_indices]
        split_payload["paths"] = [split_payload["paths"][idx] for idx in split_indices]

    label_names = embeddings["label_names"]

    model_files = {
        "linear": artifacts_dir / "models" / "linear_svm.joblib",
        "best_single_kernel": artifacts_dir / "models" / "best_single_kernel.joblib",
        "mkl": artifacts_dir / "models" / "mkl_model.joblib",
    }

    evaluation_results = {}
    comparison_rows = []
    reports_dir = ensure_dir(artifacts_dir / "reports")

    for model_name, model_path in model_files.items():
        bundle = load_joblib(model_path)
        result = evaluate_model_bundle(
            bundle=bundle,
            features=split_payload["features"],
            y_true=split_payload["labels"],
            label_names=label_names,
        )
        evaluation_results[model_name] = {
            "metrics": result["metrics"],
        }
        comparison_rows.append(
            {
                "model": model_name,
                "accuracy": result["metrics"]["accuracy"],
                "macro_f1": result["metrics"]["macro_f1"],
            }
        )
        plot_confusion_matrix(
            matrix=pd.DataFrame(result["metrics"]["confusion_matrix"]).values,
            label_names=label_names,
            title=f"{model_name} confusion matrix ({split})",
            output_path=reports_dir / f"evaluation_{split}_{model_name}.png",
        )

    save_json(reports_dir / f"evaluation_{split}.json", evaluation_results)
    comparison_df = pd.DataFrame(comparison_rows)
    comparison_df.to_csv(reports_dir / f"evaluation_{split}_comparison.csv", index=False)
    plot_baseline_scores(
        names=comparison_df["model"].tolist(),
        scores=comparison_df["macro_f1"].tolist(),
        output_path=reports_dir / f"evaluation_{split}_comparison.png",
    )
    return evaluation_results


def main() -> None:
    parser = build_config_parser("Evaluate saved SVM models on a prepared feature bundle.")
    args = parser.parse_args()
    evaluation_results = evaluate_saved_models(load_config(args.config))
    print(json.dumps(evaluation_results, indent=2, ensure_ascii=False))
