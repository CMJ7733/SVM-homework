from __future__ import annotations

import json

from mkl_svm_vision.cli import build_config_parser
from mkl_svm_vision.config import load_config
from mkl_svm_vision.models.training import train_all_models


def main() -> None:
    parser = build_config_parser("Train linear, single-kernel, and MKL SVM classifiers.")
    args = parser.parse_args()
    summary = train_all_models(load_config(args.config))
    print(json.dumps(summary, indent=2, ensure_ascii=False))

