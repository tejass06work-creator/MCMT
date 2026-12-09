import concurrent.futures
import logging
import sys
import time
from pathlib import Path
from typing import List, Optional

import httpx

REPO_ROOT = Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from clients.dev2_vision_client import VisionTrackingClient
from config.loader import get_api_base_url, resolve_camera_id

logger = logging.getLogger("vision.api_client")


def _derive_base_url(endpoint_url: Optional[str]) -> str:
    if not endpoint_url or not endpoint_url.strip():
        return get_api_base_url()
    cleaned = endpoint_url.strip().rstrip("/")
    suffix = "/api/v1/tracking/update"
    if cleaned.endswith(suffix):
        return cleaned[: -len(suffix)]
    return cleaned


class BackendClient:
    def __init__(
        self,
        endpoint_url: Optional[str] = None,
        timeout: float = 5.0,
        max_retries: int = 1,
    ):
        self.base_url = _derive_base_url(endpoint_url)
        self.endpoint_url = f"{self.base_url}/api/v1/tracking/update"
        self.timeout = timeout
        self.max_retries = max(0, max_retries)

        # Single-worker executor preserves per-camera tracklet order and thread safety for httpx.Client
        self.executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        self.client = VisionTrackingClient(base_url=self.base_url, timeout=self.timeout)

    def _send_request(
        self,
        camera_id: str,
        local_track_id: int,
        timestamp: float,
        bbox: List[int],
        appearance_vector: List[float],
    ) -> None:
        """Send tracking data to the FastAPI backend via VisionTrackingClient with retry."""
        for attempt in range(self.max_retries + 1):
            try:
                self.client.push_tracklet(
                    camera_id=camera_id,
                    local_track_id=local_track_id,
                    timestamp=timestamp,
                    bbox=bbox,
                    appearance_vector=appearance_vector,
                )
                return
            except httpx.HTTPStatusError as exc:
                logger.warning(
                    "Backend rejected tracklet | cam=%s track=%s status=%s detail=%s",
                    camera_id,
                    local_track_id,
                    exc.response.status_code,
                    exc.response.text[:200],
                )
                return
            except (httpx.TimeoutException, httpx.RequestError) as exc:
                if attempt < self.max_retries:
                    time.sleep(0.25)
                    continue
                logger.warning(
                    "Tracklet push failed after %d attempt(s) | cam=%s track=%s err=%s",
                    attempt + 1,
                    camera_id,
                    local_track_id,
                    exc,
                )
            except Exception:
                logger.exception(
                    "Unexpected error pushing tracklet | cam=%s track=%s",
                    camera_id,
                    local_track_id,
                )
                return

    def send_tracklet(
        self,
        camera_id: str,
        local_track_id: int,
        timestamp: float,
        bbox: List[int],
        appearance_vector: List[float],
    ) -> None:
        """
        Validate and asynchronously push one tracklet observation to FastAPI.
        """
        if len(bbox) != 4:
            logger.warning("Invalid bbox: expected 4 values, got %d", len(bbox))
            return

        if len(appearance_vector) != 256:
            logger.warning(
                "Invalid appearance vector: expected 256 values, got %d",
                len(appearance_vector),
            )
            return

        canonical_cam = resolve_camera_id(camera_id)
        clean_bbox = [int(coord) for coord in bbox]
        clean_vec = [float(v) for v in appearance_vector]

        self.executor.submit(
            self._send_request,
            canonical_cam,
            int(local_track_id),
            float(timestamp),
            clean_bbox,
            clean_vec,
        )

    def flush_and_close(self) -> None:
        """Wait for queued tracklet pushes to finish, then close HTTP client."""
        self.executor.shutdown(wait=True)
        self.client.close()

    def close(self) -> None:
        """Shut down the background worker and HTTP client cleanly."""
        self.flush_and_close()
