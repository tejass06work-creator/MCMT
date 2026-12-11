from pydantic import BaseModel, Field
from typing import List, Optional

# ---------------------------------------------------------
# DEV 2: Kavya's Ingestion Payloads (Edge Camera Tracking)
# ---------------------------------------------------------
class TrackletPayload(BaseModel):
    camera_id: str = Field(..., json_schema_extra={"example": "Cam_01_Classroom"})
    local_track_id: int = Field(..., json_schema_extra={"example": 42})
    timestamp: float = Field(..., json_schema_extra={"example": 1726712345.67})
    bbox: List[int] = Field(..., min_length=4, max_length=4, description="[x1, y1, x2, y2]")
    appearance_vector: List[float] = Field(..., min_length=256, max_length=256, description="OSNet Embedding")

# ---------------------------------------------------------
# DEV 4: Abhishek's Association Payloads (Global Matching)
# ---------------------------------------------------------
class MatchRequest(BaseModel):
    local_track_id: int
    camera_id: str
    global_id: str = Field(..., json_schema_extra={"example": "Student_123"})
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    transition_time_seconds: int

# ---------------------------------------------------------
# DEV 3: Vinuthna's App Payloads (Attendance & Bot)
# ---------------------------------------------------------
class AttendanceRequest(BaseModel):
    student_roll_no: str = Field(..., json_schema_extra={"example": "1BY24A1003"})
    camera_id: str
    confidence_score: float
    timestamp: float


class FaceRegisterRequest(BaseModel):
    student_roll_no: str = Field(..., json_schema_extra={"example": "1BY24A1175"})
    student_name: str = Field(..., json_schema_extra={"example": "Tejas"})
    face_vector: List[float] = Field(..., min_length=512, max_length=512, description="512-D FaceNet Embedding")


class FaceSearchRequest(BaseModel):
    face_vector: List[float] = Field(..., min_length=512, max_length=512, description="512-D FaceNet Embedding")
    threshold: float = Field(default=0.75, ge=0.0, le=1.0)
    limit: int = Field(default=3, ge=1, le=50)


class BotQueryResponse(BaseModel):
    student_name: str
    last_known_location: str
    timestamp: str
    status: str = Field(..., json_schema_extra={"example": "Found"})


class TrajectorySegment(BaseModel):
    camera_id: str
    local_track_id: int
    entry_time: float
    exit_time: float
    observation_count: int


class TrajectoryResponse(BaseModel):
    global_id: str
    camera_sequence: List[str]
    total_observations: int
    segments: List[TrajectorySegment]


class IdentityAnchorRequest(BaseModel):
    student_name: str
    student_roll_no: Optional[str] = None
    camera_id: str = "Cam_01_Classroom"
    timestamp: float
    window_seconds: float = 15.0
    face_bbox: Optional[List[int]] = None