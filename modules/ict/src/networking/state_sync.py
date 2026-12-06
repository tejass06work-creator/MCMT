"""Build synthetic API payloads from demo results without coupling algorithms."""

from __future__ import annotations

from typing import Mapping, Protocol

from .api_client import AssociationApiClient
from .schemas import (
    AssociationBatchRequest,
    AssociationBatchResponse,
    AssignmentRecord,
)


class DemoAssociationResult(Protocol):
    """Minimal result interface needed to prepare a synthetic state update."""

    valid: bool
    validation_error: str | None
    assignments: Mapping[str, str]
    match_costs: Mapping[str, float]
    unmatched_global_ids: tuple[str, ...]
    observation_labels: Mapping[str, str]


def build_sync_request(
    result: DemoAssociationResult,
    *,
    batch_id: str,
    expected_state_version: int,
) -> AssociationBatchRequest:
    """Convert a successful synthetic result to the minimal JSON sync schema.

    Only assignment IDs, optional numeric match costs, mock labels, and version
    metadata are copied. Feature vectors, images, and video are never included.
    """
    if not result.valid:
        detail = result.validation_error or "unspecified validation error"
        raise ValueError(f"Cannot sync an invalid demo result: {detail}")
    assignments = tuple(
        AssignmentRecord(
            tracklet_id=tracklet_id,
            simulated_global_id=global_id,
            match_cost=result.match_costs.get(tracklet_id),
            mock_label=result.observation_labels.get(
                tracklet_id, f"mock-{tracklet_id}"
            ),
        )
        for tracklet_id, global_id in result.assignments.items()
    )
    return AssociationBatchRequest(
        batch_id=batch_id,
        expected_state_version=expected_state_version,
        assignments=assignments,
        unmatched_global_ids=tuple(result.unmatched_global_ids),
    )


def sync_demo_result(
    client: AssociationApiClient,
    result: DemoAssociationResult,
    *,
    batch_id: str,
    expected_state_version: int,
) -> AssociationBatchResponse:
    """Build and transmit one synthetic demo result using the supplied client."""
    request = build_sync_request(
        result,
        batch_id=batch_id,
        expected_state_version=expected_state_version,
    )
    return client.post_batch(request)
