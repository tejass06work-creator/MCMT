"""Run the synthetic association demo through the in-process mock API."""

from __future__ import annotations

import json

from src.demo.synthetic_demo import run_synthetic_demo
from src.networking.mock_backend import MockAssociationBackend
from src.networking.state_sync import build_sync_request


def run_demo_to_mock_api() -> dict[str, object]:
    """Execute the complete synthetic demo-to-request-to-response flow."""
    demo_result = run_synthetic_demo()
    if not demo_result.valid:
        raise ValueError(
            f"Synthetic association demo failed validation: "
            f"{demo_result.validation_error}"
        )

    request = build_sync_request(
        demo_result,
        batch_id="synthetic-demo-terminal-0001",
        expected_state_version=0,
    )
    backend = MockAssociationBackend()
    with backend.create_client() as client:
        response = client.post_batch(request)

    return {
        "demo_result": demo_result.as_dict(),
        "request": request.to_dict(),
        "response": response.to_dict(),
    }


def main() -> None:
    """Print the synthetic synchronization exchange as formatted JSON."""
    print(json.dumps(run_demo_to_mock_api(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
