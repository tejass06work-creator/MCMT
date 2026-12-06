"""Tests for loading and validating the synthetic camera topology."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.association.topology_graph import (
    CampusTopology,
    TopologyConfigError,
    load_topology,
)


MODULE_ROOT = Path(__file__).resolve().parents[1]
TOPOLOGY_PATH = MODULE_ROOT / "config" / "campus_topology.json"


class TopologyLoadingTests(unittest.TestCase):
    def test_loads_shipped_topology_and_preserves_camera_locations(self) -> None:
        topology = load_topology(TOPOLOGY_PATH)

        self.assertEqual(set(topology.graph.nodes), {
            "Sir_MV_Block", "BSN_Block", "CV_Raman_Block"
        })
        self.assertEqual(topology.graph.number_of_edges(), 6)
        self.assertEqual(topology.graph.nodes["BSN_Block"]["location"], {"x": 35.0, "y": 0.0})
        self.assertEqual(
            topology.graph["Sir_MV_Block"]["BSN_Block"],
            {"min_transition_seconds": 40.0, "max_transition_seconds": 120.0},
        )

    def _load_document(self, document: object) -> CampusTopology:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "topology.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            return CampusTopology.from_json(path)

    def test_rejects_invalid_topology_documents(self) -> None:
        camera = {"id": "A"}
        edge = {
            "from": "A", "to": "B",
            "min_transition_seconds": 1, "max_transition_seconds": 2,
        }
        cases = [
            ([], "JSON object"),
            ({"version": 2, "cameras": [], "connections": []}, "version 1"),
            ({"version": 1, "cameras": {}, "connections": []}, "arrays"),
            ({"version": 1, "cameras": [None], "connections": []}, "Camera at index 0"),
            ({"version": 1, "cameras": [{"id": " "}], "connections": []}, "non-empty"),
            ({"version": 1, "cameras": [camera, camera], "connections": []}, "Duplicate camera"),
            ({"version": 1, "cameras": [camera], "connections": [edge]}, "unknown camera"),
            ({"version": 1, "cameras": [{"id": "A"}, {"id": "B"}], "connections": [edge, edge]}, "Duplicate connection"),
            ({"version": 1, "cameras": [{"id": "A"}, {"id": "B"}], "connections": [{**edge, "min_transition_seconds": 3}]}, "minimum transition"),
            ({"version": 1, "cameras": [{"id": "A"}, {"id": "B"}], "connections": [{**edge, "max_transition_seconds": True}]}, "numeric"),
            ({"version": 1, "cameras": [{"id": "A"}, {"id": "B"}], "connections": [{**edge, "min_transition_seconds": -1}]}, "non-negative"),
            ({"version": 1, "cameras": [{"id": "A"}, {"id": "B"}], "connections": [{**edge, "max_transition_seconds": float("inf")}]}, "finite"),
        ]
        for document, message in cases:
            with self.subTest(document=document):
                with self.assertRaisesRegex(TopologyConfigError, message):
                    self._load_document(document)

    def test_rejects_unreadable_or_malformed_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.json"
            path.write_text("{", encoding="utf-8")
            with self.assertRaises(TopologyConfigError):
                CampusTopology.from_json(path)
            with self.assertRaises(TopologyConfigError):
                CampusTopology.from_json(path.with_name("missing.json"))


class TransitionBoundaryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.topology = load_topology(TOPOLOGY_PATH)

    def test_bounds_are_inclusive_and_outside_values_are_rejected(self) -> None:
        for elapsed in (40.0, 80.0, 120.0):
            with self.subTest(elapsed=elapsed):
                self.assertTrue(self.topology.is_valid_transition("Sir_MV_Block", "BSN_Block", elapsed))
        self.assertFalse(self.topology.is_valid_transition("Sir_MV_Block", "BSN_Block", 39.999))
        self.assertFalse(self.topology.is_valid_transition("Sir_MV_Block", "BSN_Block", 120.001))

    def test_missing_direction_is_invalid(self) -> None:
        self.assertFalse(self.topology.is_valid_transition("Sir_MV_Block", "Unknown", 80))

    def test_invalid_elapsed_values_raise(self) -> None:
        for value in (True, "80", None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.topology.is_valid_transition("Sir_MV_Block", "BSN_Block", value)
        for value in (-1, float("nan"), float("inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.topology.is_valid_transition("Sir_MV_Block", "BSN_Block", value)


if __name__ == "__main__":
    unittest.main()
