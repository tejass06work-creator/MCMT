from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

DEFAULT_TOPOLOGY_PATH = Path(__file__).resolve().parent / "topology.json"
DEFAULT_ROSTER_PATH = Path(__file__).resolve().parent / "student_roster.json"


@lru_cache(maxsize=4)
def load_topology_config(config_path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Load the shared MCMT topology and vector configuration JSON."""
    path = Path(config_path) if config_path else DEFAULT_TOPOLOGY_PATH
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@lru_cache(maxsize=4)
def load_student_roster(roster_path: Optional[str | Path] = None) -> Dict[str, Dict[str, str]]:
    """Load the folder-name -> {name, roll_number} mapping JSON if present."""
    path = Path(roster_path) if roster_path else DEFAULT_ROSTER_PATH
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def get_api_base_url(config_path: Optional[str | Path] = None) -> str:
    """Return the configured MCMT FastAPI base URL (env overrides topology.json)."""
    env_url = os.getenv("MCMT_API_URL") or os.getenv("API_BASE_URL")
    if env_url and env_url.strip():
        return env_url.strip().rstrip("/")
    cfg = load_topology_config(config_path)
    return str(cfg.get("api_base_url", "http://localhost:8001")).rstrip("/")


def resolve_camera_id(
    raw_camera_id: str,
    config_path: Optional[str | Path] = None,
) -> str:
    """Map legacy or module-specific camera aliases to the canonical camera ID."""
    cleaned = raw_camera_id.strip()
    lowered = cleaned.lower()
    cfg = load_topology_config(config_path)
    for cam in cfg.get("cameras", []):
        canonical = cam["id"]
        if cleaned == canonical or cleaned in cam.get("aliases", []):
            return canonical
    for cam in cfg.get("cameras", []):
        canonical = cam["id"]
        if lowered == canonical.lower() or any(
            lowered == str(alias).strip().lower() for alias in cam.get("aliases", [])
        ):
            return canonical
    return cleaned


def get_transition_bounds(
    source_camera: str,
    target_camera: str,
    config_path: Optional[str | Path] = None,
) -> Optional[Tuple[float, float]]:
    """Return (min_transition_sec, max_transition_sec) if a directed edge exists."""
    src = resolve_camera_id(source_camera, config_path)
    dst = resolve_camera_id(target_camera, config_path)
    cfg = load_topology_config(config_path)
    for cam in cfg.get("cameras", []):
        if cam["id"] == src:
            for edge in cam.get("adjacent_cameras", []):
                if edge["target"] == dst:
                    return (
                        float(edge["min_transition_sec"]),
                        float(edge["max_transition_sec"]),
                    )
    return None
