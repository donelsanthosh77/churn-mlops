"""Load the pipeline parameters from params.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# Relative to the current folder: run every command from the project root.
PARAMS_FILE = Path("params.yaml")


def load_params(path: str | Path = PARAMS_FILE) -> dict[str, Any]:
    """Return the content of params.yaml as a dictionary."""
    # safe_load builds only plain dicts, lists, and scalars.
    # The default loader could create arbitrary objects.
    with open(path, encoding="utf-8") as f:  # explicit encoding: same result on every OS
        return yaml.safe_load(f)
