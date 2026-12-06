"""Synthetic integration tests for the association demo orchestration."""

from __future__ import annotations

import unittest

from src.association.score_matrix import ActiveIdentity, LocalTracklet
from src.demo.synthetic_demo import (
    build_synthetic_topology,
    run_synthetic_demo,
)


class SyntheticDemoIntegrationTests(unittest.TestCase):
    def test_default_demo_connects_validation_scoring_and_matching(self) -> None:
        result = run_synthetic_demo()

        self.assertTrue(result.valid)
        self.assertIsNone(result.validation_error)
        self.assertEqual(len(result.cost_matrix), 2)
        self.assertEqual([len(row) for row in result.cost_matrix], [3, 3])
        self.assertEqual(result.assignments["SYNTH_T1"], "GID_000001")
        self.assertEqual(result.assignments["SYNTH_T2"], "GID_000002")
        self.assertEqual(result.assignments["SYNTH_T3"], "GID_000003")
        self.assertEqual(result.match_costs, {"SYNTH_T1": 0.0, "SYNTH_T2": 0.0})
        self.assertEqual(result.observation_labels["SYNTH_T1"], "mock-observation-alpha")
        self.assertEqual(result.as_dict()["cost_matrix"][0][2], "forbidden")

    def test_repeated_default_demo_is_deterministic(self) -> None:
        self.assertEqual(run_synthetic_demo(), run_synthetic_demo())

    def test_empty_batches_are_valid_and_return_empty_results(self) -> None:
        result = run_synthetic_demo([], [])
        self.assertTrue(result.valid)
        self.assertEqual(result.cost_matrix, ())
        self.assertEqual(dict(result.assignments), {})
        self.assertEqual(result.unmatched_global_ids, ())

    def test_no_active_identities_allocates_synthetic_ids(self) -> None:
        tracklets = [LocalTracklet("T1", "SYNTH_B", 20.0, (1.0, 0.0))]
        result = run_synthetic_demo([], tracklets, observation_labels={"T1": "mock-only"})
        self.assertTrue(result.valid)
        self.assertEqual(result.assignments, {"T1": "GID_000001"})

    def test_invalid_inputs_return_validation_error_without_assignments(self) -> None:
        invalid_identity = ActiveIdentity("GID_X", "SYNTH_A", float("nan"), (1.0, 0.0))
        tracklet = LocalTracklet("T1", "SYNTH_B", 20.0, (1.0, 0.0))
        result = run_synthetic_demo([invalid_identity], [tracklet])
        self.assertFalse(result.valid)
        self.assertIn("finite Unix timestamp", result.validation_error)
        self.assertEqual(dict(result.assignments), {})

        unknown_label = run_synthetic_demo([], [tracklet], observation_labels={"other": "mock"})
        self.assertFalse(unknown_label.valid)
        self.assertIn("only refer to supplied tracklet IDs", unknown_label.validation_error)
        self.assertEqual(dict(unknown_label.assignments), {})

    def test_demo_topology_is_generated_and_has_no_campus_configuration(self) -> None:
        topology = build_synthetic_topology()
        self.assertEqual(set(topology.graph.nodes), {"SYNTH_A", "SYNTH_B"})
        self.assertEqual(topology.graph.number_of_edges(), 1)


if __name__ == "__main__":
    unittest.main()
