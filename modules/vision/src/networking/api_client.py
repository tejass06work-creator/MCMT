import concurrent.futures
from typing import List, Dict, Any
import requests


class BackendClient:
    def __init__(
        self,
        endpoint_url: str = "http://localhost:8000/api/v1/tracking/update",
        timeout: float = 2.0
    ):
        self.endpoint_url = endpoint_url
        self.timeout = timeout

        # Thread pool for asynchronous API requests
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=3)

        # Reuse HTTP connection
        self.session = requests.Session()

    def _send_request(self, payload: Dict[str, Any]) -> None:
        """Send tracking data to the FastAPI backend."""

        try:
            response = self.session.post(
                self.endpoint_url,
                json=payload,
                timeout=self.timeout
            )

            if response.status_code not in (200, 201, 202):
                print(f"Backend error: HTTP {response.status_code}")

        except requests.exceptions.RequestException as e:
            print(f"Request failed: {e}")

    def send_tracklet(
        self,
        camera_id: str,
        local_track_id: int,
        timestamp: float,
        bbox: List[int],
        appearance_vector: List[float]
    ) -> None:
        """
        Send one person's tracking information to the backend.

        Expected data:
        - camera_id: string
        - local_track_id: integer
        - timestamp: float
        - bbox: exactly 4 integers [x1, y1, x2, y2]
        - appearance_vector: exactly 256 floats
        """

        # Validate bounding box
        if len(bbox) != 4:
            print("Invalid bbox: expected 4 values.")
            return

        # Validate Re-ID embedding
        if len(appearance_vector) != 256:
            print("Invalid appearance vector: expected 256 values.")
            return

        # Create payload according to TrackletPayload schema
        payload = {
            "camera_id": camera_id,
            "local_track_id": local_track_id,
            "timestamp": timestamp,
            "bbox": bbox,
            "appearance_vector": appearance_vector
        }

        # Send without blocking the tracking pipeline
        self.executor.submit(self._send_request, payload)

    def close(self) -> None:
        """Shut down the background worker threads."""
        self.executor.shutdown(wait=False)
        self.session.close()