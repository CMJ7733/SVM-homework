from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import yaml
from PIL import Image

from mkl_svm_vision.config import load_config
from mkl_svm_vision.data.prepare import prepare_dataset
from mkl_svm_vision.features.extract import extract_features
from mkl_svm_vision.models.training import train_all_models
from mkl_svm_vision.pipelines.evaluate_model import evaluate_saved_models


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_end_to_end_smoke_pipeline() -> None:
    runtime_root = PROJECT_ROOT / ".test_runtime"
    runtime_root.mkdir(exist_ok=True)
    temp_dir = Path(tempfile.mkdtemp(prefix="smoke_", dir=runtime_root))

    try:
        raw_dir = temp_dir / "data" / "raw" / "fer_synth"
        _build_synthetic_directory_dataset(raw_dir)

        config_path = temp_dir / "config.yaml"
        config = {
            "project": {"name": "smoke", "random_seed": 7},
            "paths": {
                "raw_dir": "data/raw/fer_synth",
                "processed_dir": "data/processed/fer_synth",
                "manifests_dir": "data/processed/fer_synth/manifests",
                "artifacts_dir": "artifacts/smoke_run",
            },
            "data": {
                "format": "directory",
                "splits": ["train", "val", "test"],
                "class_names": ["calm", "focus", "joy"],
            },
            "feature_extractor": {
                "backbone": "raw_pixels",
                "pretrained": False,
                "weights_path": None,
                "device": "cpu",
                "image_size": 16,
                "batch_size": 4,
                "num_workers": 0,
                "normalize_mean": None,
                "normalize_std": None,
            },
            "training": {
                "svm_c_values": [1.0],
                "decision_function_shape": "ovr",
                "probability": False,
                "selection_metric": "macro_f1",
                "persist_kernel_matrices": True,
                "subset": {
                    "train_per_class": None,
                    "val_per_class": None,
                    "test_per_class": None,
                },
            },
            "kernels": {
                "specs": [
                    {"name": "linear", "type": "linear"},
                    {"name": "rbf_0_1", "type": "rbf", "gamma": 0.1},
                    {"name": "poly_2", "type": "poly", "degree": 2, "gamma": 0.1, "coef0": 1.0},
                ],
                "search": {
                    "strategy": "hybrid",
                    "random_samples": 6,
                    "grid_step": 0.5,
                    "include_uniform": True,
                    "include_one_hot": True,
                },
            },
            "prediction": {
                "model_name": "mkl_model.joblib",
                "top_k": 3,
                "detector": {"enabled": False, "weights_path": None, "conf_threshold": 0.25},
            },
            "evaluation": {"split": "test"},
        }
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

        loaded = load_config(config_path)
        prepare_dataset(loaded)
        feature_summary = extract_features(loaded)
        training_summary = train_all_models(loaded)
        evaluation_summary = evaluate_saved_models(loaded)

        artifacts_dir = temp_dir / "artifacts" / "smoke_run"
        assert Path(feature_summary["bundle_path"]).exists()
        assert (artifacts_dir / "models" / "mkl_model.joblib").exists()
        assert (artifacts_dir / "reports" / "training_summary.json").exists()
        assert (artifacts_dir / "reports" / "confusion_matrix_mkl.png").exists()
        assert training_summary["models"]["mkl"]["test_metrics"]["macro_f1"] >= 0.8
        assert evaluation_summary["mkl"]["metrics"]["macro_f1"] >= 0.8
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _build_synthetic_directory_dataset(raw_dir: Path) -> None:
    patterns = {
        "calm": (40, "vertical"),
        "focus": (140, "horizontal"),
        "joy": (230, "diag"),
    }
    split_counts = {"train": 4, "val": 2, "test": 2}

    for split, count in split_counts.items():
        for label_name, (base_value, pattern) in patterns.items():
            class_dir = raw_dir / split / label_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for idx in range(count):
                image = Image.new("RGB", (16, 16), color=(base_value, base_value, base_value))
                pixels = image.load()
                for x in range(16):
                    for y in range(16):
                        if pattern == "vertical" and x % 4 == 0:
                            pixels[x, y] = (base_value + 10, base_value + 10, base_value + 10)
                        elif pattern == "horizontal" and y % 4 == 0:
                            pixels[x, y] = (base_value + 10, base_value + 10, base_value + 10)
                        elif pattern == "diag" and (x + y + idx) % 5 == 0:
                            pixels[x, y] = (base_value - 10, base_value - 10, base_value - 10)
                image.save(class_dir / f"{label_name}_{idx:02d}.png")
