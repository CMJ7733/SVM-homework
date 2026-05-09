from __future__ import annotations

from typing import Any

import numpy as np


def build_kernel(xa: np.ndarray, xb: np.ndarray, spec: dict[str, Any]) -> np.ndarray:
    kernel_type = str(spec["type"]).lower()
    if kernel_type == "linear":
        return xa @ xb.T

    if kernel_type == "rbf":
        gamma = _resolve_gamma(spec.get("gamma", "scale"), xa)
        sq_norm_a = np.sum(xa**2, axis=1, keepdims=True)
        sq_norm_b = np.sum(xb**2, axis=1, keepdims=True).T
        sq_distance = np.maximum(sq_norm_a + sq_norm_b - 2.0 * (xa @ xb.T), 0.0)
        return np.exp(-gamma * sq_distance)

    if kernel_type == "poly":
        gamma = _resolve_gamma(spec.get("gamma", "scale"), xa)
        degree = int(spec.get("degree", 2))
        coef0 = float(spec.get("coef0", 1.0))
        return (gamma * (xa @ xb.T) + coef0) ** degree

    raise ValueError(f"Unsupported kernel type: {kernel_type}")


def compute_kernel_matrices(
    train_features: np.ndarray,
    split_features: dict[str, np.ndarray],
    specs: list[dict[str, Any]],
    dtype: np.dtype = np.float32,
) -> dict[str, dict[str, Any]]:
    kernel_lookup: dict[str, dict[str, Any]] = {}

    for spec in specs:
        name = spec["name"]
        train_kernel = build_kernel(train_features, train_features, spec).astype(dtype, copy=False)
        train_kernel = (train_kernel + train_kernel.T) / 2.0
        scale = trace_scale(train_kernel)
        train_kernel = train_kernel / scale

        split_kernels = {
            split: (build_kernel(features, train_features, spec) / scale).astype(dtype, copy=False)
            for split, features in split_features.items()
        }
        kernel_lookup[name] = {
            "spec": spec,
            "scale": float(scale),
            "train": train_kernel,
            "splits": split_kernels,
        }

    return kernel_lookup


def trace_scale(kernel: np.ndarray, eps: float = 1e-12) -> float:
    trace = float(np.trace(kernel))
    n_samples = max(int(kernel.shape[0]), 1)
    return max(trace / n_samples, eps)


def combine_weighted_kernels(
    kernel_lookup: dict[str, dict[str, Any]],
    spec_names: list[str],
    weights: np.ndarray,
    target_split: str,
    dtype: np.dtype = np.float32,
) -> np.ndarray:
    if len(spec_names) != len(weights):
        raise ValueError("Kernel weight count does not match kernel count.")

    if target_split == "train":
        combined = np.zeros_like(kernel_lookup[spec_names[0]]["train"], dtype=dtype)
        for spec_name, weight in zip(spec_names, weights):
            combined += float(weight) * kernel_lookup[spec_name]["train"]
        return combined

    combined = np.zeros_like(kernel_lookup[spec_names[0]]["splits"][target_split], dtype=dtype)
    for spec_name, weight in zip(spec_names, weights):
        combined += float(weight) * kernel_lookup[spec_name]["splits"][target_split]
    return combined


def _resolve_gamma(gamma: float | str, features: np.ndarray) -> float:
    if isinstance(gamma, (int, float)):
        return float(gamma)

    if gamma == "auto":
        return 1.0 / max(features.shape[1], 1)

    if gamma == "scale":
        variance = float(features.var())
        return 1.0 / max(features.shape[1] * variance, 1e-12)

    raise ValueError(f"Unsupported gamma value: {gamma}")

