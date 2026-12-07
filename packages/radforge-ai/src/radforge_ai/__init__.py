"""Headless local medical imaging AI runtime, bridges, and radiomics workflows."""
from pathlib import Path

__version__ = "0.1.0"


def bridge_path(name: str) -> Path:
    """Return the path to a bundled helper/bridge script or asset inside radforge_ai."""
    return Path(__file__).resolve().parent / name
