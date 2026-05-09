from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from mkl_svm_vision.cli import build_config_parser
from mkl_svm_vision.config import load_config
from mkl_svm_vision.data.dataset import build_image_transform
from mkl_svm_vision.features.backbones import build_feature_extractor, get_torch_device
from mkl_svm_vision.models.evaluation import build_model_input, predict_confidences
from mkl_svm_vision.utils.io import load_joblib


def main() -> None:
    parser = build_config_parser("Run single-image inference with a saved SVM bundle.")
    parser.add_argument("--input", required=True, help="Path to an image file.")
    args = parser.parse_args()

    config = load_config(args.config)
    artifacts_dir = Path(config["paths"]["artifacts_dir"])
    model_name = str(config.get("prediction", {}).get("model_name", "mkl_model.joblib"))
    bundle = load_joblib(artifacts_dir / "models" / model_name)

    feature_cfg = dict(bundle.get("feature_extractor_config", config["feature_extractor"]))
    device = get_torch_device(feature_cfg)
    extractor, _ = build_feature_extractor(feature_cfg)
    extractor = extractor.to(device)
    extractor.eval()

    image = Image.open(args.input).convert("RGB")
    image = _maybe_detect_face(image, config.get("prediction", {}).get("detector", {}))
    transform = build_image_transform(feature_cfg)
    tensor = transform(image).unsqueeze(0).to(device)

    with torch.inference_mode():
        embedding = extractor(tensor).cpu().numpy().astype(np.float32)

    scaled = bundle["scaler"].transform(embedding).astype(np.float32)
    model_input = build_model_input(bundle, scaled)
    probabilities = predict_confidences(bundle, model_input)[0]
    predicted_index = int(np.argmax(probabilities))
    label_names = bundle["label_names"]
    top_k = int(config.get("prediction", {}).get("top_k", 3))

    ranking = np.argsort(probabilities)[::-1][:top_k]
    result = {
        "predicted_label": label_names[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "top_k": [
            {
                "label": label_names[int(index)],
                "confidence": float(probabilities[int(index)]),
            }
            for index in ranking
        ],
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))


def _maybe_detect_face(image: Image.Image, detector_cfg: dict[str, Any]) -> Image.Image:
    if not detector_cfg.get("enabled", False):
        return image

    weights_path = detector_cfg.get("weights_path")
    if not weights_path:
        raise ValueError("Face detector is enabled but no weights_path is configured.")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics is not installed. Install the detector extra to enable face detection.") from exc

    detector = YOLO(weights_path)
    results = detector.predict(np.array(image), conf=float(detector_cfg.get("conf_threshold", 0.25)), verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        raise RuntimeError("No face detected in the input image.")

    boxes = results[0].boxes.xyxy.cpu().numpy()
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    x1, y1, x2, y2 = boxes[int(np.argmax(areas))]
    return image.crop((int(x1), int(y1), int(x2), int(y2)))

