"""Mock API transmission and synchronization tests using synthetic records."""

from __future__ import annotations

import json
import unittest

import httpx

from src.demo.synthetic_demo import run_synthetic_demo
from src.networking.api_client import (
    ApiHTTPError,
    ApiResponseError,
    ApiResponseValidationError,
    ApiTimeoutError,
    ApiTransportError,
    AssociationApiClient,
    ENDPOINT,
)
from src.networking.mock_backend import MockAssociationBackend
from src.networking.schemas import (
    AssociationBatchRequest,
    AssociationBatchResponse,
    AssignmentRecord,
    SchemaValidationError,
)
from src.networking.state_sync import build_sync_request, sync_demo_result


def make_request(
    *, batch_id: str = "synthetic-batch-0001", expected_state_version: int = 0
) -> AssociationBatchRequest:
    """Return a fixed, non-identifying synthetic request."""
    return AssociationBatchRequest(
        batch_id=batch_id,
        expected_state_version=expected_state_version,
        assignments=(
            AssignmentRecord(
                "SYNTH_T1", "GID_000001", 0.0, "mock-observation-alpha"
            ),
        ),
        unmatched_global_ids=("GID_000002",),
    )


def response_payload(
    request: AssociationBatchRequest, *, batch_id: str | None = None
) -> dict[str, object]:
    """Return the matching accepted synthetic response object."""
    return {
        "schema_version": 1,
        "batch_id": request.batch_id if batch_id is None else batch_id,
        "status": "accepted",
        "state_version": request.expected_state_version + 1,
        "accepted_tracklet_ids": [item.tracklet_id for item in request.assignments],
        "rejected_tracklet_ids": [],
        "error_code": None,
    }


class AssociationApiClientTests(unittest.TestCase):
    def test_successful_transmission_method_endpoint_payload_and_response(self) -> None:
        request = make_request()
        captured: list[httpx.Request] = []

        def handler(http_request: httpx.Request) -> httpx.Response:
            captured.append(http_request)
            return httpx.Response(200, json=response_payload(request))

        with AssociationApiClient(
            "http://test.local", timeout=1.25,
            transport=httpx.MockTransport(handler),
        ) as client:
            response = client.post_batch(request)

        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0].method, "POST")
        self.assertEqual(captured[0].url.path, ENDPOINT)
        self.assertEqual(json.loads(captured[0].content), request.to_dict())
        self.assertEqual(response, AssociationBatchResponse.from_dict(response_payload(request)))

    def test_malformed_json_raises_response_error(self) -> None:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, content=b"{not-json")
        )
        with AssociationApiClient("http://test.local", transport=transport) as client:
            with self.assertRaisesRegex(ApiResponseError, "malformed JSON"):
                client.post_batch(make_request())

    def test_invalid_response_schema_raises_validation_error(self) -> None:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(200, json={"schema_version": 1})
        )
        with AssociationApiClient("http://test.local", transport=transport) as client:
            with self.assertRaises(ApiResponseValidationError):
                client.post_batch(make_request())

    def test_mismatched_batch_id_is_rejected(self) -> None:
        request = make_request()
        transport = httpx.MockTransport(
            lambda http_request: httpx.Response(
                200, json=response_payload(request, batch_id="synthetic-other")
            )
        )
        with AssociationApiClient("http://test.local", transport=transport) as client:
            with self.assertRaisesRegex(ApiResponseValidationError, "does not match"):
                client.post_batch(request)

    def test_timeout_and_transport_failures_are_reported(self) -> None:
        def timeout_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("synthetic timeout", request=request)

        with AssociationApiClient(
            "http://test.local", transport=httpx.MockTransport(timeout_handler)
        ) as client:
            with self.assertRaises(ApiTimeoutError):
                client.post_batch(make_request())

        def transport_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("synthetic connection failure", request=request)

        with AssociationApiClient(
            "http://test.local", transport=httpx.MockTransport(transport_handler)
        ) as client:
            with self.assertRaises(ApiTransportError):
                client.post_batch(make_request())

    def test_http_error_status_is_reported(self) -> None:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(503, text="synthetic backend unavailable")
        )
        with AssociationApiClient("http://test.local", transport=transport) as client:
            with self.assertRaises(ApiHTTPError) as raised:
                client.post_batch(make_request())
        self.assertEqual(raised.exception.status_code, 503)

    def test_client_configuration_is_validated(self) -> None:
        with self.assertRaises(ValueError):
            AssociationApiClient("")
        with self.assertRaises(ValueError):
            AssociationApiClient("http://test.local", timeout=0)


class SchemaValidationTests(unittest.TestCase):
    def test_request_round_trip_and_rejects_invalid_fields(self) -> None:
        request = make_request()
        self.assertEqual(AssociationBatchRequest.from_dict(request.to_dict()), request)
        invalid_payloads = [
            {**request.to_dict(), "expected_state_version": True},
            {**request.to_dict(), "batch_id": "batch-without-synthetic-prefix"},
            {**request.to_dict(), "unexpected": "field"},
        ]
        for payload in invalid_payloads:
            with self.subTest(payload=payload), self.assertRaises(SchemaValidationError):
                AssociationBatchRequest.from_dict(payload)

    def test_response_rejects_inconsistent_tracklet_lists(self) -> None:
        payload = response_payload(make_request())
        payload["rejected_tracklet_ids"] = ["SYNTH_T1"]
        with self.assertRaises(SchemaValidationError):
            AssociationBatchResponse.from_dict(payload)


class MockBackendTests(unittest.TestCase):
    def test_accepts_batch_then_rejects_duplicate_batch_id(self) -> None:
        backend = MockAssociationBackend()
        with backend.create_client() as client:
            first = client.post_batch(make_request())
            duplicate = client.post_batch(make_request())
        self.assertEqual(first.status, "accepted")
        self.assertEqual(first.state_version, 1)
        self.assertEqual(duplicate.status, "rejected")
        self.assertEqual(duplicate.error_code, "duplicate_batch")
        self.assertEqual(duplicate.rejected_tracklet_ids, ("SYNTH_T1",))
        self.assertEqual(backend.state_version, 1)

    def test_rejects_stale_state_version_without_advancing_state(self) -> None:
        backend = MockAssociationBackend(initial_state_version=2)
        with backend.create_client() as client:
            response = client.post_batch(
                make_request(batch_id="synthetic-stale", expected_state_version=1)
            )
        self.assertEqual(response.status, "rejected")
        self.assertEqual(response.error_code, "stale_state_version")
        self.assertEqual(response.state_version, 2)
        self.assertEqual(backend.state_version, 2)


class StateSyncTests(unittest.TestCase):
    def test_demo_result_maps_to_minimal_synthetic_request(self) -> None:
        result = run_synthetic_demo()
        request = build_sync_request(
            result, batch_id="synthetic-demo-0001", expected_state_version=0
        )
        payload = request.to_dict()
        self.assertEqual(len(payload["assignments"]), 3)
        self.assertIsNone(payload["assignments"][2]["match_cost"])
        self.assertNotIn("embedding", json.dumps(payload))
        self.assertNotIn("image", json.dumps(payload))

    def test_sync_demo_result_round_trip_through_mock_backend(self) -> None:
        backend = MockAssociationBackend()
        with backend.create_client() as client:
            response = sync_demo_result(
                client,
                run_synthetic_demo(),
                batch_id="synthetic-demo-sync",
                expected_state_version=0,
            )
        self.assertEqual(response.status, "accepted")
        self.assertEqual(response.state_version, 1)
        self.assertEqual(len(response.accepted_tracklet_ids), 3)

    def test_invalid_demo_result_is_not_transmitted(self) -> None:
        from src.demo.synthetic_demo import SyntheticDemoResult

        result = SyntheticDemoResult(
            valid=False,
            validation_error="synthetic invalid fixture",
            cost_matrix=(),
            assignments={},
            match_costs={},
            unmatched_global_ids=(),
            observation_labels={},
        )
        with self.assertRaisesRegex(ValueError, "Cannot sync an invalid"):
            build_sync_request(
                result, batch_id="synthetic-invalid", expected_state_version=0
            )


if __name__ == "__main__":
    unittest.main()
