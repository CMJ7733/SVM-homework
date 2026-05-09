from __future__ import annotations

import json

from mkl_svm_vision.cli import build_config_parser
from mkl_svm_vision.config import load_config
from mkl_svm_vision.features.extract import extract_features


def main() -> None:
    parser = build_config_parser("Extract frozen visual embeddings from prepared manifests.")
    args = parser.parse_args()
    summary = extract_features(load_config(args.config))
    print(json.dumps(summary, indent=2, ensure_ascii=False))

