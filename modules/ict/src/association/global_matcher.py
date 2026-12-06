"""Conflict-free global identity assignment using the Hungarian algorithm."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class MatchResult:
    """Tracklet-to-global-ID mapping and unmatched active identities."""

    assignments: dict[str, str]
    unmatched_global_ids: tuple[str, ...]
    match_costs: dict[str, float]


class GlobalIdAllocator:
    """Allocate unique, monotonically increasing string global IDs."""

    def __init__(
        self, existing_ids: Sequence[str] = (), *, prefix: str = "GID_"
    ) -> None:
        if not prefix:
            raise ValueError("prefix must be a non-empty string.")
        self.prefix = prefix
        self._used_ids = set(existing_ids)
        if any(not isinstance(global_id, str) for global_id in self._used_ids):
            raise TypeError("existing_ids must contain only strings.")

        self._next_number = 1
        for global_id in self._used_ids:
            if global_id.startswith(prefix):
                suffix = global_id[len(prefix) :]
                if suffix.isdigit():
                    self._next_number = max(self._next_number, int(suffix) + 1)

    def reserve(self, global_id: str) -> None:
        """Mark an existing global ID as unavailable for future allocation."""
        if not isinstance(global_id, str) or not global_id:
            raise ValueError("global_id must be a non-empty string.")
        self._used_ids.add(global_id)
        if global_id.startswith(self.prefix):
            suffix = global_id[len(self.prefix) :]
            if suffix.isdigit():
                self._next_number = max(self._next_number, int(suffix) + 1)

    def allocate(self) -> str:
        """Return and reserve the next unused ID."""
        while True:
            global_id = f"{self.prefix}{self._next_number:06d}"
            self._next_number += 1
            if global_id not in self._used_ids:
                self._used_ids.add(global_id)
                return global_id


def match_tracklets(
    cost_matrix: ArrayLike,
    global_ids: Sequence[str],
    tracklet_ids: Sequence[str],
    *,
    unmatched_cost: float = 0.4,
    max_match_cost: float = 0.75,
    id_allocator: GlobalIdAllocator | None = None,
) -> MatchResult:
    """Assign tracklets to active IDs and allocate IDs for unmatched tracklets.

    The matrix must have shape ``(len(global_ids), len(tracklet_ids))``. Infinite
    entries represent forbidden transitions. Dummy rows and columns make
    unmatched outcomes explicit, so the solver never has to force a bad match.
    New IDs are allocated for unmatched tracklets; pass a persistent allocator
    across calls to keep ID allocation monotonic for the lifetime of the system.
    """
    if not math.isfinite(unmatched_cost) or unmatched_cost < 0:
        raise ValueError("unmatched_cost must be finite and non-negative.")
    if not math.isfinite(max_match_cost) or max_match_cost < 0:
        raise ValueError("max_match_cost must be finite and non-negative.")

    ids = list(global_ids)
    local_ids = list(tracklet_ids)
    if any(not isinstance(global_id, str) or not global_id for global_id in ids):
        raise ValueError("global_ids must contain non-empty strings.")
    if any(not isinstance(tracklet_id, str) or not tracklet_id for tracklet_id in local_ids):
        raise ValueError("tracklet_ids must contain non-empty strings.")
    if len(ids) != len(set(ids)):
        raise ValueError("global_ids must be unique.")
    if len(local_ids) != len(set(local_ids)):
        raise ValueError("tracklet_ids must be unique.")

    costs = np.asarray(cost_matrix, dtype=np.float64)
    expected_shape = (len(ids), len(local_ids))
    if costs.shape != expected_shape:
        raise ValueError(
            f"cost_matrix shape must be {expected_shape}, got {costs.shape}."
        )
    if np.isnan(costs).any() or np.isneginf(costs).any():
        raise ValueError("cost_matrix cannot contain NaN or negative infinity.")
    finite_costs = costs[np.isfinite(costs)]
    if (finite_costs < 0).any():
        raise ValueError("Finite cost_matrix entries must be non-negative.")

    allocator = id_allocator or GlobalIdAllocator(ids)
    for global_id in ids:
        allocator.reserve(global_id)

    global_count, tracklet_count = costs.shape
    mapping: dict[str, str] = {}
    match_costs: dict[str, float] = {}
    matched_global_indices: set[int] = set()
    matched_tracklet_indices: set[int] = set()

    if global_count and tracklet_count:
        valid = np.isfinite(costs) & (costs <= max_match_cost)
        # Every matrix cost is bounded above by the two unmatched penalties.
        # The extra margin keeps forbidden pairs unattractive even if unmatched_cost=0.
        forbidden_cost = max(
            float(np.max(finite_costs)) if finite_costs.size else 0.0,
            2.0 * unmatched_cost,
            max_match_cost,
        ) + max(1.0, 2.0 * unmatched_cost)
        augmented_size = global_count + tracklet_count
        augmented = np.full(
            (augmented_size, augmented_size), forbidden_cost, dtype=np.float64
        )

        real_costs = augmented[:global_count, :tracklet_count]
        real_costs[valid] = costs[valid]
        for global_index in range(global_count):
            augmented[
                global_index, tracklet_count + global_index
            ] = unmatched_cost
        for tracklet_index in range(tracklet_count):
            augmented[
                global_count + tracklet_index, tracklet_index
            ] = unmatched_cost
        augmented[global_count:, tracklet_count:] = 0.0

        row_indices, column_indices = linear_sum_assignment(augmented)
        for row, column in zip(row_indices, column_indices):
            if (
                row < global_count
                and column < tracklet_count
                and valid[row, column]
            ):
                tracklet_id = local_ids[column]
                mapping[tracklet_id] = ids[row]
                match_costs[tracklet_id] = float(costs[row, column])
                matched_global_indices.add(row)
                matched_tracklet_indices.add(column)

    for tracklet_index, tracklet_id in enumerate(local_ids):
        if tracklet_index not in matched_tracklet_indices:
            new_global_id = allocator.allocate()
            mapping[tracklet_id] = new_global_id

    unmatched_globals = tuple(
        global_id
        for index, global_id in enumerate(ids)
        if index not in matched_global_indices
    )
    return MatchResult(
        assignments=mapping,
        unmatched_global_ids=unmatched_globals,
        match_costs=match_costs,
    )
