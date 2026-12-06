"""Topology-aware visual and temporal association costs."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .topology_graph import CampusTopology


@dataclass(frozen=True)
class ActiveIdentity:
    """Latest cross-camera observation retained for an active global ID."""

    global_id: str
    camera_id: str
    last_seen_seconds: float
    embedding: ArrayLike


@dataclass(frozen=True)
class LocalTracklet:
    """A newly observed local tracklet awaiting a global identity assignment."""

    tracklet_id: str
    camera_id: str
    first_seen_seconds: float
    embedding: ArrayLike


def _validate_timestamp(value: float, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite Unix timestamp in seconds.")
    timestamp = float(value)
    if not math.isfinite(timestamp):
        raise ValueError(f"{label} must be a finite Unix timestamp in seconds.")
    return timestamp


def _normalize_embedding(
    embedding: ArrayLike, label: str
) -> NDArray[np.float64]:
    vector = np.asarray(embedding, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError(f"{label} must be a non-empty one-dimensional vector.")
    if not np.isfinite(vector).all():
        raise ValueError(f"{label} must contain only finite values.")
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError(f"{label} must have a non-zero L2 norm.")
    return vector / norm


def compute_cost_matrix(
    active_identities: Sequence[ActiveIdentity],
    local_tracklets: Sequence[LocalTracklet],
    topology: CampusTopology,
    *,
    visual_weight: float = 0.7,
    temporal_weight: float = 0.3,
    invalid_transition_cost: float = math.inf,
) -> NDArray[np.float64]:
    """Compute identity-by-tracklet costs, with lower values indicating a match.

    OSNet embeddings are compared using normalized cosine distance in [0, 1].
    A valid transition's temporal cost is its normalized distance from the
    midpoint of that camera edge's transition window, also in [0, 1].
    Invalid or missing directed transitions receive ``invalid_transition_cost``
    (infinity by default), allowing the matcher to reject them.
    """
    if not math.isfinite(visual_weight) or not math.isfinite(temporal_weight):
        raise ValueError("visual_weight and temporal_weight must be finite.")
    if visual_weight < 0 or temporal_weight < 0:
        raise ValueError("visual_weight and temporal_weight cannot be negative.")
    weight_total = visual_weight + temporal_weight
    if weight_total <= 0:
        raise ValueError("At least one of visual_weight or temporal_weight must be positive.")
    visual_weight /= weight_total
    temporal_weight /= weight_total

    if invalid_transition_cost != math.inf and (
        not math.isfinite(invalid_transition_cost) or invalid_transition_cost < 1.0
    ):
        raise ValueError(
            "invalid_transition_cost must be infinity or a finite value >= 1.0."
        )

    identity_ids = [identity.global_id for identity in active_identities]
    tracklet_ids = [tracklet.tracklet_id for tracklet in local_tracklets]
    if len(identity_ids) != len(set(identity_ids)):
        raise ValueError("active_identities must have unique global_id values.")
    if len(tracklet_ids) != len(set(tracklet_ids)):
        raise ValueError("local_tracklets must have unique tracklet_id values.")

    identity_embeddings: list[NDArray[np.float64]] = []
    for index, identity in enumerate(active_identities):
        if not identity.global_id or not identity.camera_id:
            raise ValueError(f"Identity at index {index} must have non-empty IDs.")
        _validate_timestamp(
            identity.last_seen_seconds,
            f"active_identities[{index}].last_seen_seconds",
        )
        identity_embeddings.append(
            _normalize_embedding(
                identity.embedding, f"active_identities[{index}].embedding"
            )
        )

    tracklet_embeddings: list[NDArray[np.float64]] = []
    for index, tracklet in enumerate(local_tracklets):
        if not tracklet.tracklet_id or not tracklet.camera_id:
            raise ValueError(f"Tracklet at index {index} must have non-empty IDs.")
        _validate_timestamp(
            tracklet.first_seen_seconds,
            f"local_tracklets[{index}].first_seen_seconds",
        )
        tracklet_embeddings.append(
            _normalize_embedding(
                tracklet.embedding, f"local_tracklets[{index}].embedding"
            )
        )

    if identity_embeddings and tracklet_embeddings:
        embedding_dimensions = {
            embedding.size
            for embedding in (*identity_embeddings, *tracklet_embeddings)
        }
        if len(embedding_dimensions) != 1:
            raise ValueError("All identity and tracklet embeddings must have equal dimensions.")

    costs = np.full(
        (len(active_identities), len(local_tracklets)),
        invalid_transition_cost,
        dtype=np.float64,
    )
    for identity_index, identity in enumerate(active_identities):
        for tracklet_index, tracklet in enumerate(local_tracklets):
            elapsed = (
                float(tracklet.first_seen_seconds)
                - float(identity.last_seen_seconds)
            )
            if not topology.is_valid_transition(
                identity.camera_id, tracklet.camera_id, elapsed
            ):
                continue

            edge = topology.graph[identity.camera_id][tracklet.camera_id]
            minimum = edge["min_transition_seconds"]
            maximum = edge["max_transition_seconds"]
            midpoint = (minimum + maximum) / 2.0
            half_window = (maximum - minimum) / 2.0
            temporal_cost = (
                0.0
                if half_window == 0.0
                else min(abs(elapsed - midpoint) / half_window, 1.0)
            )

            cosine_similarity = float(
                np.dot(
                    identity_embeddings[identity_index],
                    tracklet_embeddings[tracklet_index],
                )
            )
            cosine_similarity = min(1.0, max(-1.0, cosine_similarity))
            visual_cost = (1.0 - cosine_similarity) / 2.0
            costs[identity_index, tracklet_index] = (
                visual_weight * visual_cost + temporal_weight * temporal_cost
            )

    return costs
