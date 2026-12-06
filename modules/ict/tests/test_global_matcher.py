"""Tests for synthetic one-to-one assignment and persistent ID allocation."""

from __future__ import annotations

import unittest

import numpy as np

from src.association.global_matcher import (
    GlobalIdAllocator,
    match_tracklets,
)


class GlobalMatcherTests(unittest.TestCase):
    def test_assigns_low_cost_pairs_one_to_one(self) -> None:
        result = match_tracklets(
            [[0.1, 0.8], [0.7, 0.2]],
            ["GID_A", "GID_B"],
            ["T_A", "T_B"],
        )
        self.assertEqual(result.assignments, {"T_A": "GID_A", "T_B": "GID_B"})
        self.assertEqual(result.match_costs, {"T_A": 0.1, "T_B": 0.2})
        self.assertEqual(result.unmatched_global_ids, ())

    def test_rejects_forbidden_and_over_threshold_matches(self) -> None:
        result = match_tracklets(
            [[np.inf, 0.9]], ["GID_A"], ["T_A", "T_B"], max_match_cost=0.75
        )
        self.assertTrue(result.assignments["T_A"].startswith("GID_"))
        self.assertTrue(result.assignments["T_B"].startswith("GID_"))
        self.assertNotIn("GID_A", result.assignments.values())
        self.assertEqual(result.unmatched_global_ids, ("GID_A",))
        self.assertEqual(result.match_costs, {})

    def test_new_ids_for_unmatched_tracklets_and_reports_unmatched_globals(self) -> None:
        result = match_tracklets(
            [[0.1, np.inf], [np.inf, np.inf]],
            ["GID_A", "GID_B"],
            ["T_A", "T_B"],
        )
        self.assertEqual(result.assignments["T_A"], "GID_A")
        self.assertTrue(result.assignments["T_B"].startswith("GID_"))
        self.assertEqual(result.unmatched_global_ids, ("GID_B",))

    def test_empty_input_shapes_are_supported(self) -> None:
        neither = match_tracklets(np.empty((0, 0)), [], [])
        self.assertEqual(neither.assignments, {})
        self.assertEqual(neither.unmatched_global_ids, ())
        self.assertEqual(neither.match_costs, {})

        no_tracklets = match_tracklets(np.empty((2, 0)), ["GID_A", "GID_B"], [])
        self.assertEqual(no_tracklets.assignments, {})
        self.assertEqual(no_tracklets.unmatched_global_ids, ("GID_A", "GID_B"))

        no_active_ids = match_tracklets(np.empty((0, 2)), [], ["T_A", "T_B"])
        self.assertEqual(set(no_active_ids.assignments), {"T_A", "T_B"})
        self.assertEqual(len(set(no_active_ids.assignments.values())), 2)

    def test_validates_matrix_and_ids(self) -> None:
        invalid_cases = (
            ([[0.1]], ["GID_A"], ["T_A", "T_B"]),
            ([[np.nan]], ["GID_A"], ["T_A"]),
            ([[-np.inf]], ["GID_A"], ["T_A"]),
            ([[-0.1]], ["GID_A"], ["T_A"]),
            ([[0.1]], ["GID_A", "GID_A"], ["T_A"]),
            ([[0.1]], ["GID_A"], ["T_A", "T_A"]),
        )
        for matrix, gids, tids in invalid_cases:
            with self.subTest(matrix=matrix, gids=gids, tids=tids), self.assertRaises(ValueError):
                match_tracklets(matrix, gids, tids)
        with self.assertRaises(ValueError):
            match_tracklets([[0.1]], [""], ["T_A"])
        with self.assertRaises(ValueError):
            match_tracklets([[0.1]], ["GID_A"], [""])

    def test_validates_assignment_thresholds(self) -> None:
        for options in ({"unmatched_cost": -1}, {"unmatched_cost": float("inf")}, {"max_match_cost": -1}, {"max_match_cost": float("nan")}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                match_tracklets(np.empty((0, 0)), [], [], **options)


class GlobalIdAllocatorTests(unittest.TestCase):
    def test_allocates_monotonically_and_skips_reserved_ids(self) -> None:
        allocator = GlobalIdAllocator(["GID_000001", "GID_000003", "other"])
        self.assertEqual(allocator.allocate(), "GID_000004")
        allocator.reserve("GID_000006")
        self.assertEqual(allocator.allocate(), "GID_000007")

    def test_persistent_allocator_continues_across_match_calls(self) -> None:
        allocator = GlobalIdAllocator(["GID_000004"])
        first = match_tracklets(np.empty((0, 1)), [], ["T_A"], id_allocator=allocator)
        second = match_tracklets(np.empty((0, 1)), [], ["T_B"], id_allocator=allocator)
        self.assertEqual(first.assignments["T_A"], "GID_000005")
        self.assertEqual(second.assignments["T_B"], "GID_000006")

    def test_allocator_rejects_invalid_prefix_or_reserved_id(self) -> None:
        with self.assertRaises(ValueError):
            GlobalIdAllocator(prefix="")
        with self.assertRaises(TypeError):
            GlobalIdAllocator(["GID_1", 2])
        with self.assertRaises(ValueError):
            GlobalIdAllocator().reserve("")


if __name__ == "__main__":
    unittest.main()
