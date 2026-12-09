"""Load campus camera topology and validate tracklet transitions."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any

import networkx as nx


class TopologyConfigError(ValueError):
    """Raised when the campus topology configuration is invalid."""


class CampusTopology:
    """Directed camera graph with valid transition-time windows.

    Connection bounds are inclusive. A missing directed edge means that the
    transition is physically impossible and is rejected.
    """

    def __init__(
        self,
        graph: nx.DiGraph,
        aliases: dict[str, str] | None = None,
    ) -> None:
        self.graph = graph
        self._aliases = dict(aliases or {})

    def resolve_camera(self, camera_id: str) -> str:
        """Resolve any registered alias to its canonical camera ID."""
        cleaned = camera_id.strip()
        return self._aliases.get(cleaned, cleaned)

    @classmethod
    def from_json(cls, config_path: str | Path) -> CampusTopology:
        """Load and validate a schema-version-1 topology JSON file."""
        path = Path(config_path)
        try:
            with path.open("r", encoding="utf-8") as config_file:
                config = json.load(config_file)
        except (OSError, json.JSONDecodeError) as exc:
            raise TopologyConfigError(
                f"Could not load topology config {path}: {exc}"
            ) from exc

        if not isinstance(config, dict):
            raise TopologyConfigError("Topology config must be a JSON object.")
        if config.get("version") != 1:
            raise TopologyConfigError("Topology config must use schema version 1.")

        cameras = config.get("cameras")
        connections = config.get("connections")
        if not isinstance(cameras, list) or not isinstance(connections, list):
            raise TopologyConfigError(
                "Topology config must contain 'cameras' and 'connections' arrays."
            )

        graph = nx.DiGraph()
        for index, camera in enumerate(cameras):
            if not isinstance(camera, dict):
                raise TopologyConfigError(f"Camera at index {index} must be an object.")
            camera_id = camera.get("id")
            if not isinstance(camera_id, str) or not camera_id.strip():
                raise TopologyConfigError(
                    f"Camera at index {index} must have a non-empty string 'id'."
                )
            if camera_id in graph:
                raise TopologyConfigError(f"Duplicate camera id: {camera_id!r}.")
            graph.add_node(
                camera_id,
                **{key: value for key, value in camera.items() if key != "id"},
            )

        for index, connection in enumerate(connections):
            if not isinstance(connection, dict):
                raise TopologyConfigError(
                    f"Connection at index {index} must be an object."
                )

            source = connection.get("from")
            target = connection.get("to")
            if (
                not isinstance(source, str)
                or not isinstance(target, str)
                or source not in graph
                or target not in graph
            ):
                raise TopologyConfigError(
                    f"Connection at index {index} references an unknown camera: "
                    f"{source!r} -> {target!r}."
                )
            if graph.has_edge(source, target):
                raise TopologyConfigError(
                    f"Duplicate connection: {source!r} -> {target!r}."
                )

            minimum = cls._transition_bound(
                connection, "min_transition_seconds", index
            )
            maximum = cls._transition_bound(
                connection, "max_transition_seconds", index
            )
            if minimum > maximum:
                raise TopologyConfigError(
                    f"Connection at index {index} has a minimum transition time "
                    "greater than its maximum."
                )

            graph.add_edge(
                source,
                target,
                min_transition_seconds=minimum,
                max_transition_seconds=maximum,
            )

        return cls(graph)

    @classmethod
    def from_unified_config(
        cls,
        config_path: str | Path | None = None,
        *,
        same_camera_reentry_seconds: float = 15.0,
    ) -> CampusTopology:
        """Build CampusTopology directly from the unified config/topology.json."""
        repo_root = Path(__file__).resolve().parents[4]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        from config.loader import load_topology_config

        try:
            config = load_topology_config(config_path)
        except (OSError, json.JSONDecodeError) as exc:
            raise TopologyConfigError(
                f"Could not load unified topology config: {exc}"
            ) from exc

        cameras = config.get("cameras")
        if not isinstance(cameras, list) or not cameras:
            raise TopologyConfigError("Unified topology config must define 'cameras'.")

        graph = nx.DiGraph()
        aliases: dict[str, str] = {}

        for index, camera in enumerate(cameras):
            if not isinstance(camera, dict):
                raise TopologyConfigError(f"Camera at index {index} must be an object.")
            camera_id = camera.get("id")
            if not isinstance(camera_id, str) or not camera_id.strip():
                raise TopologyConfigError(
                    f"Camera at index {index} must have a non-empty string 'id'."
                )
            canonical_id = camera_id.strip()
            if canonical_id in graph:
                raise TopologyConfigError(f"Duplicate camera id: {canonical_id!r}.")
            graph.add_node(
                canonical_id,
                **{key: value for key, value in camera.items() if key != "id"},
            )
            aliases[canonical_id] = canonical_id
            for alias in camera.get("aliases", []):
                if isinstance(alias, str) and alias.strip():
                    aliases[alias.strip()] = canonical_id

        for camera in cameras:
            source = camera["id"].strip()
            for edge_idx, edge in enumerate(camera.get("adjacent_cameras", [])):
                target_raw = edge.get("target")
                target = aliases.get(str(target_raw).strip(), str(target_raw).strip())
                if target not in graph:
                    raise TopologyConfigError(
                        f"Adjacent camera {target_raw!r} from {source!r} is unknown."
                    )
                minimum = float(edge["min_transition_sec"])
                maximum = float(edge["max_transition_sec"])
                if minimum < 0 or minimum > maximum:
                    raise TopologyConfigError(
                        f"Invalid transition bounds on {source!r} -> {target!r} (edge {edge_idx})."
                    )
                graph.add_edge(
                    source,
                    target,
                    min_transition_seconds=minimum,
                    max_transition_seconds=maximum,
                )

            if same_camera_reentry_seconds > 0 and not graph.has_edge(source, source):
                graph.add_edge(
                    source,
                    source,
                    min_transition_seconds=0.0,
                    max_transition_seconds=float(same_camera_reentry_seconds),
                )

        return cls(graph, aliases=aliases)

    @staticmethod
    def _transition_bound(
        connection: dict[str, Any], field: str, index: int
    ) -> float:
        value = connection.get(field)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TopologyConfigError(
                f"Connection at index {index} must have a numeric {field!r}."
            )
        bound = float(value)
        if not math.isfinite(bound) or bound < 0:
            raise TopologyConfigError(
                f"Connection at index {index} must have a finite, non-negative "
                f"{field!r}."
            )
        return bound

    def is_valid_transition(
        self, source_camera: str, target_camera: str, elapsed_seconds: float
    ) -> bool:
        """Return whether elapsed time fits the directed connection's bounds."""
        if isinstance(elapsed_seconds, bool) or not isinstance(
            elapsed_seconds, (int, float)
        ):
            raise TypeError("elapsed_seconds must be a finite, non-negative number.")
        elapsed = float(elapsed_seconds)
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("elapsed_seconds must be a finite, non-negative number.")
        src = self.resolve_camera(source_camera)
        dst = self.resolve_camera(target_camera)
        if not self.graph.has_edge(src, dst):
            return False

        edge = self.graph[src][dst]
        return (
            edge["min_transition_seconds"]
            <= elapsed
            <= edge["max_transition_seconds"]
        )


def load_topology(config_path: str | Path) -> CampusTopology:
    """Convenience function to load a campus topology from JSON."""
    return CampusTopology.from_json(config_path)


def load_unified_topology(
    config_path: str | Path | None = None,
    *,
    same_camera_reentry_seconds: float = 15.0,
) -> CampusTopology:
    """Convenience function to load the unified config/topology.json."""
    return CampusTopology.from_unified_config(
        config_path,
        same_camera_reentry_seconds=same_camera_reentry_seconds,
    )
