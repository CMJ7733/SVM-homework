from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from mkl_svm_vision.data.dataset import ImageManifestDataset, collate_with_paths, load_split_manifest
from mkl_svm_vision.features.backbones import build_feature_extractor, get_torch_device
from mkl_svm_vision.utils.io import ensure_dir, load_json


def extract_features(config: dict[str, Any]) -> dict[str, Any]:
    feature_cfg = config["feature_extractor"]
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    embeddings_dir = ensure_dir(artifacts_dir / "embeddings")
    manifests_dir = Path(config["paths"]["manifests_dir"])
    project_root = Path(config["project_root"])

    label_mapping = load_json(manifests_dir / "label_mapping.json")
    label_names = [label_mapping[str(idx)] for idx in sorted(int(key) for key in label_mapping.keys())]

    device = get_torch_device(feature_cfg)
    extractor, feature_dim = build_feature_extractor(feature_cfg)
    extractor = extractor.to(device)
    extractor.eval()

    split_payloads: dict[str, Any] = {}
    for split in config["data"]["splits"]:
        manifest_df = load_split_manifest(manifests_dir, split)
        split_payloads[split] = _extract_split(
            config=config,
            feature_cfg=feature_cfg,
            extractor=extractor,
            device=device,
            manifest_df=manifest_df,
            project_root=project_root,
            split=split,
        )

    bundle = {
        "label_names": label_names,
        "feature_dim": feature_dim,
        "feature_extractor": {
            "backbone": feature_cfg.get("backbone", "resnet18"),
            "pretrained": bool(feature_cfg.get("pretrained", True)),
            "weights_path": feature_cfg.get("weights_path"),
            "device": feature_cfg.get("device", "auto"),
            "image_size": int(feature_cfg.get("image_size", 224)),
            "normalize_mean": feature_cfg.get("normalize_mean"),
            "normalize_std": feature_cfg.get("normalize_std"),
        },
        "splits": split_payloads,
    }

    bundle_path = embeddings_dir / "feature_bundle.joblib"
    joblib.dump(bundle, bundle_path)
    return {
        "bundle_path": str(bundle_path),
        "feature_dim": feature_dim,
        "splits": {split: payload["features"].shape for split, payload in split_payloads.items()},
    }


def _extract_split(
    config: dict[str, Any],
    feature_cfg: dict[str, Any],
    extractor: torch.nn.Module,
    device: torch.device,
    manifest_df: pd.DataFrame,
    project_root: Path,
    split: str,
) -> dict[str, Any]:
    num_workers = int(feature_cfg.get("num_workers", 4))
    batch_size = int(feature_cfg.get("batch_size", 32))

    dataset = ImageManifestDataset(manifest_df=manifest_df, project_root=project_root, feature_cfg=feature_cfg)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        collate_fn=collate_with_paths,
    )

    all_features: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_paths: list[str] = []

    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device)
            embeddings = extractor(images).cpu().numpy().astype(np.float32)
            all_features.append(embeddings)
            all_labels.append(batch["labels"].cpu().numpy().astype(np.int64))
            all_paths.extend(batch["paths"])

    features = np.concatenate(all_features, axis=0) if all_features else np.empty((0, 0), dtype=np.float32)
    labels = np.concatenate(all_labels, axis=0) if all_labels else np.empty((0,), dtype=np.int64)

    return {
        "features": features,
        "labels": labels,
        "paths": all_paths,
        "split": split,
    }
