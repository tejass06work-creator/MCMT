"""Tests for synthetic topology-aware visual and temporal costs."""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np

from src.association.score_matrix import (
    ActiveIdentity,
    LocalTracklet,
    compute_cost_matrix,
)
from src.association.topology_graph import load_topology


TOPOLOGY_PATH = Path(__file__).resolve().parents[1] / "config" / "campus_topology.json"


class ScoreMatrixTests(unittest.TestCase):
    def setUp(self) -> None:
        self.topology = load_topology(TOPOLOGY_PATH)

    def identity(self, *, timestamp: float = 1_000.0, embedding=(1.0, 0.0), camera="Sir_MV_Block", gid="GID_A"):
        return ActiveIdentity(gid, camera, timestamp, embedding)

    def tracklet(self, *, timestamp: float = 1_080.0, embedding=(1.0, 0.0), camera="BSN_Block", tid="T_A"):
        return LocalTracklet(tid, camera, timestamp, embedding)

    def test_identical_embeddings_at_transition_midpoint_have_zero_cost(self) -> None:
        costs = compute_cost_matrix([self.identity()], [self.tracklet()], self.topology)
        np.testing.assert_allclose(costs, [[0.0]])

    def test_visual_and_temporal_costs_follow_documented_normalization(self) -> None:
        # Orthogonal unit embeddings have cosine similarity 0 and visual cost 0.5.
        # The minimum transition boundary has temporal cost 1.0.
        costs = compute_cost_matrix(
            [self.identity()],
            [self.tracklet(timestamp=1_040.0, embedding=(0.0, 1.0))],
            self.topology,
        )
        self.assertAlmostEqual(costs[0, 0], 0.7 * 0.5 + 0.3 * 1.0)

    def test_weights_are_normalized_and_invalid_transitions_are_infinite(self) -> None:
        costs = compute_cost_matrix(
            [self.identity()],
            [self.tracklet(timestamp=1_039.0)],
            self.topology,
            visual_weight=7,
            temporal_weight=3,
        )
        self.assertTrue(math.isinf(costs[0, 0]))
        self.assertEqual(costs.shape, (1, 1))

    def test_custom_invalid_transition_cost_is_used(self) -> None:
        costs = compute_cost_matrix(
            [self.identity()],
            [self.tracklet(camera="Unknown")],
            self.topology,
            invalid_transition_cost=1.25,
        )
        self.assertEqual(costs[0, 0], 1.25)

    def test_zero_width_transition_window_has_zero_temporal_cost(self) -> None:
        topology = load_topology(TOPOLOGY_PATH)
        topology.graph["Sir_MV_Block"]["BSN_Block"]["max_transition_seconds"] = 40.0
        costs = compute_cost_matrix(
            [self.identity()], [self.tracklet(timestamp=1_040.0)], topology,
            visual_weight=0, temporal_weight=1,
        )
        self.assertEqual(costs[0, 0], 0.0)

    def test_empty_inputs_return_correct_matrix_shapes(self) -> None:
        self.assertEqual(compute_cost_matrix([], [], self.topology).shape, (0, 0))
        self.assertEqual(compute_cost_matrix([self.identity()], [], self.topology).shape, (1, 0))
        self.assertEqual(compute_cost_matrix([], [self.tracklet()], self.topology).shape, (0, 1))

    def test_rejects_invalid_weights_and_invalid_sentinel(self) -> None:
        invalid_options = (
            {"visual_weight": -1},
            {"temporal_weight": float("inf")},
            {"visual_weight": 0, "temporal_weight": 0},
            {"invalid_transition_cost": 0.99},
            {"invalid_transition_cost": float("nan")},
        )
        for options in invalid_options:
            with self.subTest(options=options), self.assertRaises(ValueError):
                compute_cost_matrix([], [], self.topology, **options)

    def test_rejects_duplicate_ids_bad_timestamps_and_bad_embeddings(self) -> None:
        duplicate = [self.identity(gid="same"), self.identity(gid="same", camera="BSN_Block")]
        with self.assertRaisesRegex(ValueError, "unique global_id"):
            compute_cost_matrix(duplicate, [], self.topology)
        with self.assertRaisesRegex(ValueError, "unique tracklet_id"):
            compute_cost_matrix([], [self.tracklet(tid="same"), self.tracklet(tid="same", camera="Sir_MV_Block")], self.topology)

        for timestamp in (True, "1000"):
            with self.subTest(timestamp=timestamp), self.assertRaises(TypeError):
                compute_cost_matrix([self.identity(timestamp=timestamp)], [], self.topology)
        for timestamp in (float("nan"), float("inf")):
            with self.subTest(timestamp=timestamp), self.assertRaises(ValueError):
                compute_cost_matrix([self.identity(timestamp=timestamp)], [], self.topology)

        for embedding in ((), (0.0, 0.0), (1.0, float("nan")), ((1.0, 2.0),)):
            with self.subTest(embedding=embedding), self.assertRaises(ValueError):
                compute_cost_matrix([self.identity(embedding=embedding)], [], self.topology)

    def test_rejects_embedding_dimension_mismatch(self) -> None:
        with self.assertRaisesRegex(ValueError, "equal dimensions"):
            compute_cost_matrix(
                [self.identity(embedding=(1.0, 0.0))],
                [self.tracklet(embedding=(1.0, 0.0, 0.0))],
                self.topology,
            )


if __name__ == "__main__":
    unittest.main()
