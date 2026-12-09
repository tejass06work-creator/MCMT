from typing import Any, Dict, List, Optional
import httpx


class ICTAssociationClient:
    """Starter HTTP client for Dev 4 (Abhishek) cross-camera association & trajectory."""

    def __init__(self, base_url: str = "http://localhost:8001", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "ICTAssociationClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def get_unassociated_tracklets(
        self,
        since_timestamp: float = 0.0,
        limit: int = 100,
        include_vectors: bool = False,
    ) -> Dict[str, Any]:
        """Fetch recent tracklets that do not yet have a global_id."""
        response = self._client.get(
            "/api/v1/tracking/unassociated",
            params={
                "since_timestamp": since_timestamp,
                "limit": limit,
                "include_vectors": include_vectors,
            },
        )
        response.raise_for_status()
        return response.json()

    def get_active_gallery(self, since_timestamp: float = 0.0) -> Dict[str, Any]:
        """Fetch aggregated global identity centroids and last-seen metadata."""
        response = self._client.get(
            "/api/v1/tracking/gallery",
            params={"since_timestamp": since_timestamp},
        )
        response.raise_for_status()
        return response.json()

    def search_similar_tracklets(
        self,
        appearance_vector: List[float],
        min_timestamp: Optional[float] = None,
        limit: int = 5,
    ) -> Dict[str, Any]:
        """Search Qdrant appearance_embeddings for top-K similar tracklets."""
        payload: Dict[str, Any] = {
            "appearance_vector": appearance_vector,
            "limit": limit,
        }
        if min_timestamp is not None:
            payload["min_timestamp"] = min_timestamp
        response = self._client.post("/api/v1/tracking/search", json=payload)
        response.raise_for_status()
        return response.json()

    def merge_identity(
        self,
        local_track_id: int,
        camera_id: str,
        global_id: str,
        confidence_score: float,
        transition_time_seconds: int,
    ) -> Dict[str, Any]:
        """Assign a confirmed global_id to a local tracklet and update live location."""
        response = self._client.post(
            "/api/v1/tracking/merge",
            json={
                "local_track_id": local_track_id,
                "camera_id": camera_id,
                "global_id": global_id,
                "confidence_score": confidence_score,
                "transition_time_seconds": transition_time_seconds,
            },
        )
        response.raise_for_status()
        return response.json()

    def get_trajectory(self, global_id: str) -> Dict[str, Any]:
        """Fetch chronological cross-camera trajectory segments for a global_id."""
        response = self._client.get(f"/api/v1/tracking/trajectory/{global_id}")
        response.raise_for_status()
        return response.json()
