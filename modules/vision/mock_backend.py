from typing import List
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

app = FastAPI(title="Mock Tejas Backend")

# Exact TrackletPayload contract
class TrackletPayload(BaseModel):
    camera_id: str = Field(..., description="Unique identifier for the camera node")
    local_track_id: int = Field(..., description="ByteTrack assigned local ID")
    timestamp: float = Field(..., description="Unix timestamp of the frame")
    bbox: List[int] = Field(..., min_length=4, max_length=4, description="Bounding box [x1, y1, x2, y2]")
    appearance_vector: List[float] = Field(..., min_length=256, max_length=256, description="OSNet 256-D embedding")

    model_config = ConfigDict(from_attributes=True)

received_count = 0

@app.post("/api/v1/tracking/update")
async def receive_tracking_update(payload: TrackletPayload):
    global received_count
    received_count += 1
    print(
        f"[200 OK #{received_count}] Cam: {payload.camera_id} | "
        f"Track ID: {payload.local_track_id} | "
        f"BBox: {payload.bbox} | "
        f"Vec Len: {len(payload.appearance_vector)}"
    )
    return {"status": "received", "count": received_count}

if __name__ == "__main__":
    print("[*] Starting Mock Backend on http://localhost:8000 ...")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")