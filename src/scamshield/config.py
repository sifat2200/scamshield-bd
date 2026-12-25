"""Configuration loading and project paths."""
from __future__ import annotations

import json
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml


def find_root(start: Path | None = None) -> Path:
    """Walk up from `start` until a folder with configs/config.yaml is found."""
    here = (start or Path.cwd()).resolve()
    for p in [here, *here.parents]:
        if (p / "configs" / "config.yaml").exists():
            return p
    return here


@dataclass
class Config:
    root: Path
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path | None = None, root: str | Path | None = None) -> "Config":
        root_p = Path(root).resolve() if root else find_root()
        cfg_path = Path(path) if path else root_p / "configs" / "config.yaml"
        with open(cfg_path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return cls(root=root_p, raw=data)

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self.raw.get(key, default)

    def path(self, key: str) -> Path:
        p = self.root / self.raw["paths"][key]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def processed_csv(self) -> Path:
        return self.path("processed_dir") / "dataset.csv"

    @property
    def figures(self) -> Path:
        p = self.path("reports_dir") / "figures"
        p.mkdir(parents=True, exist_ok=True)
        return p


def environment_info() -> dict[str, str]:
    """Versions that belong in every run log."""
    import numpy
    import pandas
    import scipy
    import sklearn

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": numpy.__version__,
        "pandas": pandas.__version__,
        "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


class RunLog:
    """A JSON file that collects every number that may reach the report."""

    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, Any] = {}
        if path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))

    def update(self, section: str, value: Any) -> None:
        self.data[section] = value
        self.data.setdefault("environment", {})
        self.data["environment"] = environment_info()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2, ensure_ascii=False, default=_jsonable),
                             encoding="utf-8")


def _jsonable(o: Any) -> Any:
    import numpy as np

    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)
