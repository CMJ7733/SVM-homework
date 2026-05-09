from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


_PATH_FIELDS = (
    ("paths", "raw_dir"),
    ("paths", "processed_dir"),
    ("paths", "manifests_dir"),
    ("paths", "artifacts_dir"),
    ("feature_extractor", "weights_path"),
    ("prediction", "detector", "weights_path"),
)


def _resolve_project_root(config_path: Path) -> Path:
    if config_path.parent.name == "configs":
        return config_path.parent.parent.resolve()
    return config_path.parent.resolve()


def _resolve_path(project_root: Path, value: str | None) -> str | None:
    if not value:
        return value
    path = Path(value)
    return str(path if path.is_absolute() else (project_root / path).resolve())


def load_config(config_path: str | Path) -> dict[str, Any]:
    path = Path(config_path).resolve()
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    resolved = deepcopy(config)
    project_root = _resolve_project_root(path)
    resolved["config_path"] = str(path)
    resolved["project_root"] = str(project_root)

    for field_path in _PATH_FIELDS:
        target = resolved
        for key in field_path[:-1]:
            target = target.setdefault(key, {})
        leaf = field_path[-1]
        target[leaf] = _resolve_path(project_root, target.get(leaf))

    return resolved


def get_random_seed(config: dict[str, Any]) -> int:
    return int(config.get("project", {}).get("random_seed", 42))

