"""Deterministic, fully synthetic demonstration of association orchestration.

All feature vectors, timestamps, camera labels, and observation labels in this
module are artificial examples. This module does not read video or image data.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile
from typing import Mapping, Sequence

from src.association.global_matcher import GlobalIdAllocator, match_tracklets
from src.association.score_matrix import (
    ActiveIdentity,
    LocalTracklet,
    compute_cost_matrix,
)
from src.association.topology_graph import CampusTopology


SYNTHETIC_TOPOLOGY = {
    "version": 1,
    "cameras": [{"id": "SYNTH_A"}, {"id": "SYNTH_B"}],
    "connections": [
        {
            "from": "SYNTH_A",
            "to": "SYNTH_B",
            "min_transition_seconds": 10.0,
            "max_transition_seconds": 30.0,
        }
    ],
}


@dataclass(frozen=True)
class SyntheticDemoResult:
    """Serializable summary of validation, costs, and simulated assignments."""

    valid: bool
    validation_error: str | None
    cost_matrix: tuple[tuple[float, ...], ...]
    assignments: Mapping[str, str]
    match_costs: Mapping[str, float]
    unmatched_global_ids: tuple[str, ...]
    observation_labels: Mapping[str, str]

    def as_dict(self) -> dict[str, object]:
        """Return JSON-friendly output, representing forbidden costs as text."""
        return {
            "valid": self.valid,
            "validation_error": self.validation_error,
            "cost_matrix": [
                [value if math.isfinite(value) else "forbidden" for value in row]
                for row in self.cost_matrix
            ],
            "assignments": dict(self.assignments),
            "match_costs": dict(self.match_costs),
            "unmatched_global_ids": list(self.unmatched_global_ids),
            "observation_labels": dict(self.observation_labels),
        }


def build_synthetic_topology() -> CampusTopology:
    """Load a small generated topology through the existing JSON loader."""
    with tempfile.TemporaryDirectory(prefix="synthetic_association_") as directory:
        config_path = Path(directory) / "topology.json"
        config_path.write_text(json.dumps(SYNTHETIC_TOPOLOGY), encoding="utf-8")
        return CampusTopology.from_json(config_path)


def make_synthetic_batch() -> tuple[list[ActiveIdentity], list[LocalTracklet], dict[str, str]]:
    """Create reproducible feature vectors and labels for a tiny demo batch."""
    active_identities = [
        ActiveIdentity("GID_000001", "SYNTH_A", 1_000.0, (1.0, 0.0, 0.0)),
        ActiveIdentity("GID_000002", "SYNTH_A", 1_000.0, (0.0, 1.0, 0.0)),
    ]
    local_tracklets = [
        LocalTracklet("SYNTH_T1", "SYNTH_B", 1_020.0, (1.0, 0.0, 0.0)),
        LocalTracklet("SYNTH_T2", "SYNTH_B", 1_020.0, (0.0, 1.0, 0.0)),
        # Artificial timestamp outside the configured edge window: gets a new ID.
        LocalTracklet("SYNTH_T3", "SYNTH_B", 1_040.0, (0.0, 0.0, 1.0)),
    ]
    labels = {
        "SYNTH_T1": "mock-observation-alpha",
        "SYNTH_T2": "mock-observation-beta",
        "SYNTH_T3": "mock-observation-gamma",
    }
    return active_identities, local_tracklets, labels


def run_synthetic_demo(
    active_identities: Sequence[ActiveIdentity] | None = None,
    local_tracklets: Sequence[LocalTracklet] | None = None,
    *,
    observation_labels: Mapping[str, str] | None = None,
    topology: CampusTopology | None = None,
) -> SyntheticDemoResult:
    """Validate, score, and match one synthetic batch.

    Omitted data selects the deterministic built-in batch. Empty sequences are
    valid inputs. Validation errors from the association APIs are returned in
    ``validation_error`` and no partial assignment is produced.
    """
    using_default_batch = active_identities is None and local_tracklets is None
    default_identities, default_tracklets, default_labels = make_synthetic_batch()
    identities = default_identities if active_identities is None else list(active_identities)
    tracklets = default_tracklets if local_tracklets is None else list(local_tracklets)
    if observation_labels is not None:
        labels = dict(observation_labels)
    elif using_default_batch:
        labels = dict(default_labels)
    else:
        labels = {}
    config = build_synthetic_topology() if topology is None else topology

    try:
        tracklet_ids = [tracklet.tracklet_id for tracklet in tracklets]
        if set(labels) - set(tracklet_ids):
            raise ValueError("observation_labels may only refer to supplied tracklet IDs.")
        for tracklet_id, label in labels.items():
            if not isinstance(label, str) or not label:
                raise ValueError(f"Observation label for {tracklet_id!r} must be a non-empty string.")

        costs = compute_cost_matrix(identities, tracklets, config)
        match = match_tracklets(
            costs,
            [identity.global_id for identity in identities],
            tracklet_ids,
            id_allocator=GlobalIdAllocator(
                [identity.global_id for identity in identities]
            ),
        )
    except (TypeError, ValueError) as exc:
        return SyntheticDemoResult(
            valid=False,
            validation_error=str(exc),
            cost_matrix=(),
            assignments={},
            match_costs={},
            unmatched_global_ids=(),
            observation_labels=labels,
        )

    return SyntheticDemoResult(
        valid=True,
        validation_error=None,
        cost_matrix=tuple(tuple(float(value) for value in row) for row in costs),
        assignments=match.assignments,
        match_costs=match.match_costs,
        unmatched_global_ids=match.unmatched_global_ids,
        observation_labels={
            tracklet_id: labels.get(tracklet_id, f"mock-{tracklet_id}")
            for tracklet_id in tracklet_ids
        },
    )


def main() -> None:
    """Print the deterministic synthetic demo result as formatted JSON."""
    print(json.dumps(run_synthetic_demo().as_dict(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
