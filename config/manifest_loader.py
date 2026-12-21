#!/usr/bin/env python
import yaml
from pathlib import Path

def load_manifest(path: str = "config/manifest.yaml"):
    """Load the YAML manifest and return a plain dict."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Manifest not found: {path}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data