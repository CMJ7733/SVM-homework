from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from mkl_svm_vision.kernels.base import combine_weighted_kernels, compute_kernel_matrices
from mkl_svm_vision.kernels.search import generate_weight_candidates
from mkl_svm_vision.models.evaluation import compute_classification_metrics, metric_value
from mkl_svm_vision.utils.io import ensure_dir, load_joblib, save_joblib, save_json
from mkl_svm_vision.utils.plotting import plot_baseline_scores, plot_confusion_matrix, plot_kernel_weights


def train_all_models(config: dict[str, Any]) -> dict[str, Any]:
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    embeddings_path = artifacts_dir / "embeddings" / "feature_bundle.joblib"
    feature_bundle = load_joblib(embeddings_path)
    label_names = list(feature_bundle["label_names"])
    selection_metric = str(config["training"].get("selection_metric", "macro_f1"))
    seed = int(config["project"]["random_seed"])

    selected_splits, selected_indices = _select_training_subsets(
        feature_bundle["splits"],
        config["training"].get("subset", {}),
        seed,
    )

    label_encoder = LabelEncoder()
    label_encoder.fit(label_names)

    scaler = StandardScaler()
    scaler.fit(selected_splits["train"]["features"])

    scaled_splits = {
        split: {
            **payload,
            "features": scaler.transform(payload["features"]).astype(np.float32),
        }
        for split, payload in selected_splits.items()
    }

    save_joblib(artifacts_dir / "scaler.joblib", scaler)
    save_joblib(artifacts_dir / "label_encoder.joblib", label_encoder)

    kernel_lookup = compute_kernel_matrices(
        train_features=scaled_splits["train"]["features"],
        split_features={
            "val": scaled_splits["val"]["features"],
            "test": scaled_splits["test"]["features"],
        },
        specs=config["kernels"]["specs"],
    )

    if bool(config["training"].get("persist_kernel_matrices", True)):
        save_joblib(
            artifacts_dir / "kernel_matrices" / "kernel_bundle.joblib",
            {
                "kernel_lookup": kernel_lookup,
                "split_indices": selected_indices,
            },
        )

    c_values = [float(value) for value in config["training"].get("svm_c_values", [1.0])]
    decision_function_shape = str(config["training"].get("decision_function_shape", "ovr"))
    probability = bool(config["training"].get("probability", False))

    linear_result = _train_linear_baseline(
        scaled_splits=scaled_splits,
        label_names=label_names,
        c_values=c_values,
        decision_function_shape=decision_function_shape,
        probability=probability,
        selection_metric=selection_metric,
        seed=seed,
    )
    single_kernel_result = _train_best_single_kernel(
        scaled_splits=scaled_splits,
        kernel_lookup=kernel_lookup,
        label_names=label_names,
        c_values=c_values,
        decision_function_shape=decision_function_shape,
        probability=probability,
        selection_metric=selection_metric,
        seed=seed,
    )
    mkl_result = _train_mkl_model(
        scaled_splits=scaled_splits,
        kernel_lookup=kernel_lookup,
        kernel_specs=config["kernels"]["specs"],
        search_cfg=config["kernels"]["search"],
        label_names=label_names,
        c_values=c_values,
        decision_function_shape=decision_function_shape,
        probability=probability,
        selection_metric=selection_metric,
        seed=seed,
    )

    models_dir = ensure_dir(artifacts_dir / "models")
    save_joblib(models_dir / "linear_svm.joblib", _finalize_bundle(linear_result["bundle"], scaler, label_names, feature_bundle))
    save_joblib(
        models_dir / "best_single_kernel.joblib",
        _finalize_bundle(single_kernel_result["bundle"], scaler, label_names, feature_bundle),
    )
    save_joblib(models_dir / "mkl_model.joblib", _finalize_bundle(mkl_result["bundle"], scaler, label_names, feature_bundle))

    reports_dir = ensure_dir(artifacts_dir / "reports")
    summary = {
        "selection_metric": selection_metric,
        "split_indices": selected_indices,
        "split_sizes": {split: int(payload["features"].shape[0]) for split, payload in scaled_splits.items()},
        "models": {
            "linear": linear_result["summary"],
            "best_single_kernel": single_kernel_result["summary"],
            "mkl": mkl_result["summary"],
        },
    }
    save_json(reports_dir / "training_summary.json", summary)

    comparison_df = pd.DataFrame(
        [
            _comparison_row("linear", linear_result),
            _comparison_row("best_single_kernel", single_kernel_result),
            _comparison_row("mkl", mkl_result),
        ]
    )
    comparison_df.to_csv(reports_dir / "baseline_comparison.csv", index=False)
    plot_baseline_scores(
        names=comparison_df["model"].tolist(),
        scores=comparison_df["test_macro_f1"].tolist(),
        output_path=reports_dir / "baseline_comparison.png",
    )

    _save_result_plots(reports_dir, label_names, linear_result, single_kernel_result, mkl_result)
    return summary


def _select_training_subsets(
    split_payloads: dict[str, Any],
    subset_cfg: dict[str, Any],
    seed: int,
) -> tuple[dict[str, Any], dict[str, list[int]]]:
    rng = np.random.default_rng(seed)
    selected: dict[str, Any] = {}
    selected_indices: dict[str, list[int]] = {}

    for split, payload in split_payloads.items():
        per_class_limit = subset_cfg.get(f"{split}_per_class")
        indices = _sample_per_class(payload["labels"], per_class_limit, rng)
        selected_indices[split] = indices.tolist()
        selected[split] = {
            "features": payload["features"][indices],
            "labels": payload["labels"][indices],
            "paths": [payload["paths"][idx] for idx in indices],
        }

    return selected, selected_indices


def _sample_per_class(labels: np.ndarray, per_class_limit: int | None, rng: np.random.Generator) -> np.ndarray:
    if not per_class_limit:
        return np.arange(len(labels), dtype=np.int64)

    selected_indices: list[int] = []
    for label in sorted(np.unique(labels)):
        label_indices = np.flatnonzero(labels == label)
        if len(label_indices) <= int(per_class_limit):
            chosen = label_indices
        else:
            chosen = np.sort(rng.choice(label_indices, size=int(per_class_limit), replace=False))
        selected_indices.extend(chosen.tolist())
    return np.array(sorted(selected_indices), dtype=np.int64)


def _train_linear_baseline(
    scaled_splits: dict[str, Any],
    label_names: list[str],
    c_values: list[float],
    decision_function_shape: str,
    probability: bool,
    selection_metric: str,
    seed: int,
) -> dict[str, Any]:
    best_result: dict[str, Any] | None = None
    x_train, y_train = scaled_splits["train"]["features"], scaled_splits["train"]["labels"]
    x_val, y_val = scaled_splits["val"]["features"], scaled_splits["val"]["labels"]
    x_test, y_test = scaled_splits["test"]["features"], scaled_splits["test"]["labels"]

    for c_value in c_values:
        classifier = SVC(
            C=c_value,
            kernel="linear",
            probability=probability,
            decision_function_shape=decision_function_shape,
            random_state=seed,
        )
        classifier.fit(x_train, y_train)
        val_pred = classifier.predict(x_val)
        val_metrics = compute_classification_metrics(y_val, val_pred, label_names)
        candidate = {
            "classifier": classifier,
            "val_metrics": val_metrics,
            "selection_score": metric_value(val_metrics, selection_metric),
            "c_value": c_value,
        }
        if _is_better(candidate, best_result):
            best_result = candidate

    assert best_result is not None
    test_pred = best_result["classifier"].predict(x_test)
    test_metrics = compute_classification_metrics(y_test, test_pred, label_names)
    bundle = {
        "model_type": "linear",
        "classifier": best_result["classifier"],
    }
    return {
        "bundle": bundle,
        "summary": {
            "best_c": best_result["c_value"],
            "val_metrics": best_result["val_metrics"],
            "test_metrics": test_metrics,
        },
        "test_metrics": test_metrics,
    }


def _train_best_single_kernel(
    scaled_splits: dict[str, Any],
    kernel_lookup: dict[str, dict[str, Any]],
    label_names: list[str],
    c_values: list[float],
    decision_function_shape: str,
    probability: bool,
    selection_metric: str,
    seed: int,
) -> dict[str, Any]:
    best_result: dict[str, Any] | None = None
    y_train = scaled_splits["train"]["labels"]
    y_val = scaled_splits["val"]["labels"]
    y_test = scaled_splits["test"]["labels"]

    for kernel_name, kernel_payload in kernel_lookup.items():
        for c_value in c_values:
            classifier = SVC(
                C=c_value,
                kernel="precomputed",
                probability=probability,
                decision_function_shape=decision_function_shape,
                random_state=seed,
            )
            classifier.fit(kernel_payload["train"], y_train)
            val_pred = classifier.predict(kernel_payload["splits"]["val"])
            val_metrics = compute_classification_metrics(y_val, val_pred, label_names)
            candidate = {
                "classifier": classifier,
                "kernel_name": kernel_name,
                "kernel_spec": kernel_payload["spec"],
                "kernel_scale": kernel_payload["scale"],
                "val_metrics": val_metrics,
                "selection_score": metric_value(val_metrics, selection_metric),
                "c_value": c_value,
            }
            if _is_better(candidate, best_result):
                best_result = candidate

    assert best_result is not None
    best_kernel_name = best_result["kernel_name"]
    test_pred = best_result["classifier"].predict(kernel_lookup[best_kernel_name]["splits"]["test"])
    test_metrics = compute_classification_metrics(y_test, test_pred, label_names)
    bundle = {
        "model_type": "single_kernel",
        "classifier": best_result["classifier"],
        "train_features_scaled": scaled_splits["train"]["features"],
        "kernel_spec": best_result["kernel_spec"],
        "kernel_scale": best_result["kernel_scale"],
    }
    return {
        "bundle": bundle,
        "summary": {
            "best_c": best_result["c_value"],
            "kernel_name": best_kernel_name,
            "val_metrics": best_result["val_metrics"],
            "test_metrics": test_metrics,
        },
        "test_metrics": test_metrics,
    }


def _train_mkl_model(
    scaled_splits: dict[str, Any],
    kernel_lookup: dict[str, dict[str, Any]],
    kernel_specs: list[dict[str, Any]],
    search_cfg: dict[str, Any],
    label_names: list[str],
    c_values: list[float],
    decision_function_shape: str,
    probability: bool,
    selection_metric: str,
    seed: int,
) -> dict[str, Any]:
    best_result: dict[str, Any] | None = None
    y_train = scaled_splits["train"]["labels"]
    y_val = scaled_splits["val"]["labels"]
    y_test = scaled_splits["test"]["labels"]
    spec_names = [spec["name"] for spec in kernel_specs]
    weight_candidates = generate_weight_candidates(len(spec_names), search_cfg, seed)

    for c_value in c_values:
        for weights in weight_candidates:
            train_kernel = combine_weighted_kernels(kernel_lookup, spec_names, weights, "train")
            val_kernel = combine_weighted_kernels(kernel_lookup, spec_names, weights, "val")

            classifier = SVC(
                C=c_value,
                kernel="precomputed",
                probability=probability,
                decision_function_shape=decision_function_shape,
                random_state=seed,
            )
            classifier.fit(train_kernel, y_train)
            val_pred = classifier.predict(val_kernel)
            val_metrics = compute_classification_metrics(y_val, val_pred, label_names)
            candidate = {
                "classifier": classifier,
                "weights": weights.copy(),
                "val_metrics": val_metrics,
                "selection_score": metric_value(val_metrics, selection_metric),
                "c_value": c_value,
            }
            if _is_better(candidate, best_result):
                best_result = candidate

    assert best_result is not None
    test_kernel = combine_weighted_kernels(kernel_lookup, spec_names, best_result["weights"], "test")
    test_pred = best_result["classifier"].predict(test_kernel)
    test_metrics = compute_classification_metrics(y_test, test_pred, label_names)
    weight_map = {name: float(weight) for name, weight in zip(spec_names, best_result["weights"])}
    bundle = {
        "model_type": "mkl",
        "classifier": best_result["classifier"],
        "train_features_scaled": scaled_splits["train"]["features"],
        "kernel_specs": kernel_specs,
        "kernel_scales": {name: payload["scale"] for name, payload in kernel_lookup.items()},
        "kernel_weights": weight_map,
    }
    return {
        "bundle": bundle,
        "summary": {
            "best_c": best_result["c_value"],
            "kernel_weights": weight_map,
            "val_metrics": best_result["val_metrics"],
            "test_metrics": test_metrics,
        },
        "test_metrics": test_metrics,
    }


def _finalize_bundle(
    bundle: dict[str, Any],
    scaler: StandardScaler,
    label_names: list[str],
    feature_bundle: dict[str, Any],
) -> dict[str, Any]:
    finalized = dict(bundle)
    finalized["scaler"] = scaler
    finalized["label_names"] = label_names
    finalized["feature_extractor_config"] = feature_bundle["feature_extractor"]
    return finalized


def _is_better(candidate: dict[str, Any], incumbent: dict[str, Any] | None) -> bool:
    if incumbent is None:
        return True
    candidate_score = float(candidate["selection_score"])
    incumbent_score = float(incumbent["selection_score"])
    if candidate_score > incumbent_score:
        return True
    if np.isclose(candidate_score, incumbent_score) and float(candidate.get("c_value", 0.0)) < float(
        incumbent.get("c_value", 0.0)
    ):
        return True
    return False


def _comparison_row(model_name: str, result: dict[str, Any]) -> dict[str, Any]:
    return {
        "model": model_name,
        "val_accuracy": result["summary"]["val_metrics"]["accuracy"],
        "val_macro_f1": result["summary"]["val_metrics"]["macro_f1"],
        "test_accuracy": result["summary"]["test_metrics"]["accuracy"],
        "test_macro_f1": result["summary"]["test_metrics"]["macro_f1"],
    }


def _save_result_plots(
    reports_dir: Path,
    label_names: list[str],
    linear_result: dict[str, Any],
    single_kernel_result: dict[str, Any],
    mkl_result: dict[str, Any],
) -> None:
    plot_confusion_matrix(
        matrix=np.array(linear_result["summary"]["test_metrics"]["confusion_matrix"]),
        label_names=label_names,
        title="Linear SVM Confusion Matrix",
        output_path=reports_dir / "confusion_matrix_linear.png",
    )
    plot_confusion_matrix(
        matrix=np.array(single_kernel_result["summary"]["test_metrics"]["confusion_matrix"]),
        label_names=label_names,
        title="Best Single Kernel SVM Confusion Matrix",
        output_path=reports_dir / "confusion_matrix_single_kernel.png",
    )
    plot_confusion_matrix(
        matrix=np.array(mkl_result["summary"]["test_metrics"]["confusion_matrix"]),
        label_names=label_names,
        title="MKL SVM Confusion Matrix",
        output_path=reports_dir / "confusion_matrix_mkl.png",
    )
    plot_kernel_weights(
        weights=mkl_result["summary"]["kernel_weights"],
        output_path=reports_dir / "kernel_weights.png",
    )

