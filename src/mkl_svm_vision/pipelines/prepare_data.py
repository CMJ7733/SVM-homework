from __future__ import annotations

import json

from mkl_svm_vision.cli import build_config_parser
from mkl_svm_vision.config import load_config
from mkl_svm_vision.data.prepare import prepare_dataset


def main() -> None:
    parser = build_config_parser("Prepare FER2013 or directory-formatted image data.")
    args = parser.parse_args()
    summary = prepare_dataset(load_config(args.config))
    print(json.dumps(summary, indent=2, ensure_ascii=False))

