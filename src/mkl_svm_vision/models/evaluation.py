from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from mkl_svm_vision.kernels.base import build_kernel


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(len(label_names)))
    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(label_names)),
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": report,
        "confusion_matrix": matrix.tolist(),
    }


def metric_value(metrics: dict[str, Any], metric_name: str) -> float:
    if metric_name == "accuracy":
        return float(metrics["accuracy"])
    return float(metrics["macro_f1"])


def evaluate_model_bundle(
    bundle: dict[str, Any],
    features: np.ndarray,
    y_true: np.ndarray,
    label_names: list[str],
) -> dict[str, Any]:
    scaler = bundle["scaler"]
    features_scaled = scaler.transform(features).astype(np.float32)
    model_input = build_model_input(bundle, features_scaled)
    y_pred = bundle["classifier"].predict(model_input)
    metrics = compute_classification_metrics(y_true=y_true, y_pred=y_pred, label_names=label_names)
    probabilities = predict_confidences(bundle, model_input)
    return {
        "predictions": y_pred,
        "probabilities": probabilities,
        "metrics": metrics,
    }


def build_model_input(bundle: dict[str, Any], features_scaled: np.ndarray) -> np.ndarray:
    model_type = bundle["model_type"]
    if model_type == "linear":
        return features_scaled

    if model_type == "single_kernel":
        spec = bundle["kernel_spec"]
        scale = float(bundle["kernel_scale"])
        return (build_kernel(features_scaled, bundle["train_features_scaled"], spec) / scale).astype(np.float32)

    if model_type == "mkl":
        train_features = bundle["train_features_scaled"]
        combined = np.zeros((features_scaled.shape[0], train_features.shape[0]), dtype=np.float32)
        for spec in bundle["kernel_specs"]:
            weight = float(bundle["kernel_weights"][spec["name"]])
            scale = float(bundle["kernel_scales"][spec["name"]])
            combined += weight * (build_kernel(features_scaled, train_features, spec) / scale).astype(np.float32)
        return combined

    raise ValueError(f"Unsupported model bundle type: {model_type}")


def predict_confidences(bundle: dict[str, Any], model_input: np.ndarray) -> np.ndarray:
    classifier = bundle["classifier"]
    if hasattr(classifier, "predict_proba") and getattr(classifier, "probability", False):
        return classifier.predict_proba(model_input)
    scores = classifier.decision_function(model_input)
    return _softmax_scores(scores)


def _softmax_scores(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores)
    if scores.ndim == 1:
        scores = np.column_stack([-scores, scores])
    scores = scores - scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    return exp_scores / exp_scores.sum(axis=1, keepdims=True)

