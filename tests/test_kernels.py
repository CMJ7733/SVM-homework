from __future__ import annotations

import numpy as np

from mkl_svm_vision.kernels.base import combine_weighted_kernels, compute_kernel_matrices, trace_scale
from mkl_svm_vision.kernels.search import generate_weight_candidates


def test_kernel_bundle_shapes_and_symmetry() -> None:
    train = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    val = np.array([[0.5, 0.5]], dtype=np.float32)
    specs = [
        {"name": "linear", "type": "linear"},
        {"name": "rbf", "type": "rbf", "gamma": 0.5},
    ]

    kernel_lookup = compute_kernel_matrices(train, {"val": val, "test": val}, specs)

    assert set(kernel_lookup.keys()) == {"linear", "rbf"}
    for payload in kernel_lookup.values():
        assert payload["train"].shape == (3, 3)
        assert payload["splits"]["val"].shape == (1, 3)
        assert np.allclose(payload["train"], payload["train"].T)
        assert trace_scale(payload["train"]) > 0


def test_weight_candidates_lie_on_simplex() -> None:
    candidates = generate_weight_candidates(3, {"strategy": "hybrid", "random_samples": 8, "grid_step": 0.5}, 7)
    assert candidates.shape[1] == 3
    assert np.allclose(candidates.sum(axis=1), 1.0)
    assert np.all(candidates >= 0.0)


def test_combined_kernel_matches_input_shape() -> None:
    train = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    val = np.array([[0.25, 0.75]], dtype=np.float32)
    specs = [
        {"name": "linear", "type": "linear"},
        {"name": "poly", "type": "poly", "degree": 2, "gamma": 1.0, "coef0": 1.0},
    ]
    kernel_lookup = compute_kernel_matrices(train, {"val": val, "test": val}, specs)
    combined_train = combine_weighted_kernels(kernel_lookup, ["linear", "poly"], np.array([0.4, 0.6]), "train")
    combined_val = combine_weighted_kernels(kernel_lookup, ["linear", "poly"], np.array([0.4, 0.6]), "val")

    assert combined_train.shape == (2, 2)
    assert combined_val.shape == (1, 2)

