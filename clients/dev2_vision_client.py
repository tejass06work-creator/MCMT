from typing import Any, Dict, List
import httpx


class VisionTrackingClient:
    """Starter HTTP client for Dev 2 (Kavya) edge camera tracklet ingestion."""

    def __init__(self, base_url: str = "http://localhost:8001", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "VisionTrackingClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def push_tracklet(
        self,
        camera_id: str,
        local_track_id: int,
        timestamp: float,
        bbox: List[int],
        appearance_vector: List[float],
    ) -> Dict[str, Any]:
        """Push a local camera tracklet observation and 256-D OSNet vector."""
        payload = {
            "camera_id": camera_id,
            "local_track_id": local_track_id,
            "timestamp": timestamp,
            "bbox": bbox,
            "appearance_vector": appearance_vector,
        }
        response = self._client.post("/api/v1/tracking/update", json=payload)
        response.raise_for_status()
        return response.json()
