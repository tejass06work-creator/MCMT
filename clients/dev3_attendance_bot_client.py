from typing import Any, Dict, List, Optional
import httpx


class AttendanceBotClient:
    """Starter HTTP client for Dev 3 (Vinuthna) face attendance & Telegram NLP bot."""

    def __init__(self, base_url: str = "http://localhost:8001", timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "AttendanceBotClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def register_student(self, name: str, roll_number: str) -> Dict[str, Any]:
        """Register a student profile in PostgreSQL."""
        response = self._client.post(
            "/api/v1/attendance/register",
            json={"name": name, "roll_number": roll_number},
        )
        response.raise_for_status()
        return response.json()

    def register_face(
        self,
        roll_number: str,
        name: str,
        face_vector: List[float],
    ) -> Dict[str, Any]:
        """Enroll a 512-D FaceNet embedding into Qdrant."""
        response = self._client.post(
            "/api/v1/attendance/face/register",
            json={
                "student_roll_no": roll_number,
                "student_name": name,
                "face_vector": face_vector,
            },
        )
        response.raise_for_status()
        return response.json()

    def search_face(
        self,
        face_vector: List[float],
        threshold: float = 0.75,
        limit: int = 3,
    ) -> Dict[str, Any]:
        """Search enrolled face embeddings by cosine similarity."""
        response = self._client.post(
            "/api/v1/attendance/face/search",
            json={
                "face_vector": face_vector,
                "threshold": threshold,
                "limit": limit,
            },
        )
        response.raise_for_status()
        return response.json()

    def mark_attendance(
        self,
        roll_number: str,
        camera_id: str,
        confidence_score: float,
        timestamp: float,
    ) -> Dict[str, Any]:
        """Log verified attendance and update Redis live location."""
        response = self._client.post(
            "/api/v1/attendance/mark",
            json={
                "student_roll_no": roll_number,
                "camera_id": camera_id,
                "confidence_score": confidence_score,
                "timestamp": timestamp,
            },
        )
        response.raise_for_status()
        return response.json()

    def get_attendance_logs(
        self,
        roll_number: Optional[str] = None,
        camera_id: Optional[str] = None,
        limit: int = 50,
    ) -> List[Dict[str, Any]]:
        """Fetch attendance history records joined with student metadata."""
        params: Dict[str, Any] = {"limit": limit}
        if roll_number is not None:
            params["roll_number"] = roll_number
        if camera_id is not None:
            params["camera_id"] = camera_id
        response = self._client.get("/api/v1/attendance/logs", params=params)
        response.raise_for_status()
        return response.json()

    def get_student_location(self, student_name: str) -> Dict[str, Any]:
        """Query a student's last known camera location (Redis with DB fallback)."""
        response = self._client.get(f"/api/v1/bot/location/{student_name}")
        response.raise_for_status()
        return response.json()

    def get_all_live_locations(self) -> Dict[str, Any]:
        """Fetch all active live locations currently cached in Redis."""
        response = self._client.get("/api/v1/bot/live")
        response.raise_for_status()
        return response.json()

    def get_students(self) -> List[Dict[str, Any]]:
        """List all registered students from PostgreSQL."""
        response = self._client.get("/api/v1/attendance/students")
        response.raise_for_status()
        return response.json()

    def anchor_identity(
        self,
        student_name: str,
        camera_id: str,
        timestamp: float,
        student_roll_no: Optional[str] = None,
        window_seconds: float = 15.0,
        face_bbox: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Anchor an anonymous/provisional tracklet at camera_id to a student's name."""
        body: Dict[str, Any] = {
            "student_name": student_name,
            "student_roll_no": student_roll_no,
            "camera_id": camera_id,
            "timestamp": timestamp,
            "window_seconds": window_seconds,
        }
        if face_bbox is not None:
            body["face_bbox"] = face_bbox
        response = self._client.post("/api/v1/tracking/anchor", json=body)
        response.raise_for_status()
        return response.json()

    def get_trajectory(self, global_id: str) -> Dict[str, Any]:
        """Fetch chronological cross-camera trajectory segments for a student."""
        response = self._client.get(f"/api/v1/tracking/trajectory/{global_id}")
        response.raise_for_status()
        return response.json()
