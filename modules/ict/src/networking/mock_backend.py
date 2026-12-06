"""Deterministic in-process API backend implemented with HTTPX MockTransport."""

from __future__ import annotations

import json

import httpx

from .api_client import AssociationApiClient, ENDPOINT
from .schemas import AssociationBatchRequest, SchemaValidationError


class MockAssociationBackend:
    """Accept batches and simulate duplicate or stale-version rejections."""

    def __init__(self, *, initial_state_version: int = 0) -> None:
        if (
            isinstance(initial_state_version, bool)
            or not isinstance(initial_state_version, int)
            or initial_state_version < 0
        ):
            raise ValueError("initial_state_version must be a non-negative integer.")
        self.state_version = initial_state_version
        self._accepted_batch_ids: set[str] = set()
        self.request_payloads: list[dict[str, object]] = []
        self.transport = httpx.MockTransport(self._handle_request)

    def create_client(self, *, timeout: float = 5.0) -> AssociationApiClient:
        """Create a client wired to this backend without opening a socket."""
        return AssociationApiClient(
            "http://mock.local", timeout=timeout, transport=self.transport
        )

    def _handle_request(self, request: httpx.Request) -> httpx.Response:
        if request.method != "POST" or request.url.path != ENDPOINT:
            return self._json_response(404, {"error": "not_found"})
        try:
            payload = json.loads(request.content.decode("utf-8"))
            batch = AssociationBatchRequest.from_dict(payload)
        except (UnicodeDecodeError, json.JSONDecodeError, SchemaValidationError) as exc:
            return self._json_response(400, {"error": "invalid_request", "detail": str(exc)})

        self.request_payloads.append(batch.to_dict())
        tracklet_ids = tuple(item.tracklet_id for item in batch.assignments)

        if batch.batch_id in self._accepted_batch_ids:
            return self._rejection(batch, "duplicate_batch")
        if batch.expected_state_version != self.state_version:
            return self._rejection(batch, "stale_state_version")

        self.state_version += 1
        self._accepted_batch_ids.add(batch.batch_id)
        response = {
            "schema_version": 1,
            "batch_id": batch.batch_id,
            "status": "accepted",
            "state_version": self.state_version,
            "accepted_tracklet_ids": list(tracklet_ids),
            "rejected_tracklet_ids": [],
            "error_code": None,
        }
        return self._json_response(200, response)

    def _rejection(
        self, batch: AssociationBatchRequest, error_code: str
    ) -> httpx.Response:
        response = {
            "schema_version": 1,
            "batch_id": batch.batch_id,
            "status": "rejected",
            "state_version": self.state_version,
            "accepted_tracklet_ids": [],
            "rejected_tracklet_ids": [
                item.tracklet_id for item in batch.assignments
            ],
            "error_code": error_code,
        }
        return self._json_response(200, response)

    @staticmethod
    def _json_response(status_code: int, payload: dict[str, object]) -> httpx.Response:
        return httpx.Response(status_code, json=payload)
