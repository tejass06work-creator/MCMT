"""End-to-end tests for synthetic demo synchronization with the mock API."""

from __future__ import annotations

import unittest

from src.demo.synthetic_demo import run_synthetic_demo
from src.networking.mock_backend import MockAssociationBackend
from src.networking.state_sync import sync_demo_result


class SyntheticDemoNetworkingIntegrationTests(unittest.TestCase):
    def test_demo_result_is_transmitted_and_accepted_by_mock_backend(self) -> None:
        result = run_synthetic_demo()
        backend = MockAssociationBackend()

        with backend.create_client() as client:
            response = sync_demo_result(
                client,
                result,
                batch_id="synthetic-demo-integration-0001",
                expected_state_version=0,
            )

        self.assertTrue(result.valid)
        self.assertEqual(response.status, "accepted")
        self.assertEqual(response.state_version, 1)
        self.assertEqual(
            set(response.accepted_tracklet_ids), set(result.assignments)
        )
        transmitted = backend.request_payloads[0]
        self.assertEqual(transmitted["batch_id"], "synthetic-demo-integration-0001")
        self.assertEqual(
            {
                item["tracklet_id"]: item["simulated_global_id"]
                for item in transmitted["assignments"]
            },
            dict(result.assignments),
        )
        self.assertNotIn("embedding", str(transmitted))

    def test_demo_result_receives_stale_state_rejection(self) -> None:
        result = run_synthetic_demo()
        backend = MockAssociationBackend(initial_state_version=2)

        with backend.create_client() as client:
            response = sync_demo_result(
                client,
                result,
                batch_id="synthetic-demo-stale-0001",
                expected_state_version=1,
            )

        self.assertEqual(response.status, "rejected")
        self.assertEqual(response.error_code, "stale_state_version")
        self.assertEqual(response.state_version, 2)
        self.assertEqual(set(response.rejected_tracklet_ids), set(result.assignments))
        self.assertEqual(backend.state_version, 2)


if __name__ == "__main__":
    unittest.main()
