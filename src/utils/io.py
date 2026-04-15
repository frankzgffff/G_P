"""Filesystem and serialization helpers."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def timestamp_now() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def save_json(data: Any, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=True)


def load_json(input_path: str | Path) -> Any:
    with Path(input_path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_yaml(data: Any, output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def copy_text_file(source_path: str | Path, target_path: str | Path) -> None:
    source = Path(source_path)
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(source.read_text(encoding="utf-8"), encoding="utf-8")


def find_latest_run_dir(output_root: str | Path, method: str, preset: str) -> Path | None:
    root = Path(output_root)
    if not root.exists():
        return None
    structured_method_dir = root / method.upper()
    if structured_method_dir.is_dir():
        candidates = [path for path in structured_method_dir.glob("seed_*") if path.is_dir()]
        if candidates:
            return sorted(candidates)[-1]
    pattern = f"*_{method}_{preset}_seed*"
    candidates = [path for path in root.glob(pattern) if path.is_dir()]
    if not candidates:
        return None
    return sorted(candidates)[-1]
