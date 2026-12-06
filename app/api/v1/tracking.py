import uuid
from typing import List, Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue, Range
from datetime import datetime, timezone
from app.redis.cache import update_live_location
from app.qdrant.client import qdrant_client, APPEARANCE_COLLECTION
from app.schemas.contracts import (
    TrackletPayload,
    MatchRequest,
    TrajectorySegment,
    TrajectoryResponse,
)

router = APIRouter()


class VectorSearchRequest(BaseModel):
    appearance_vector: List[float] = Field(..., min_length=256, max_length=256)
    min_timestamp: Optional[float] = None
    limit: int = 5


@router.post("/update")
async def ingest_tracklet(payload: TrackletPayload):
    """Dev 2 (Kavya): Pushes local tracklet embeddings from edge cameras."""
    point_id = str(uuid.uuid4())
    point = PointStruct(
        id=point_id,
        vector=payload.appearance_vector,
        payload={
            "camera_id": payload.camera_id,
            "local_track_id": payload.local_track_id,
            "timestamp": payload.timestamp,
            "bbox": payload.bbox,
            "global_id": None,
        },
    )
    await qdrant_client.upsert(
        collection_name=APPEARANCE_COLLECTION,
        points=[point],
    )
    return {"status": "ingested", "point_id": point_id}


@router.get("/unassociated")
async def get_unassociated_tracklets(since_timestamp: float = 0.0, limit: int = 100):
    """Dev 4 (Abhishek): Fetches recent tracklets that do not have a global_id yet."""
    scroll_filter = Filter(
        must=[
            FieldCondition(key="timestamp", range=Range(gte=since_timestamp)),
        ]
    )
    points, _ = await qdrant_client.scroll(
        collection_name=APPEARANCE_COLLECTION,
        scroll_filter=scroll_filter,
        limit=limit,
        with_payload=True,
        with_vectors=True,
    )
    unassociated = [
        {
            "point_id": p.id,
            "vector": p.vector,
            "payload": p.payload,
        }
        for p in points
        if p.payload and p.payload.get("global_id") is None
    ]
    return {"count": len(unassociated), "tracklets": unassociated}


@router.post("/search")
async def search_similar_tracklets(query: VectorSearchRequest):
    """Dev 4 (Abhishek): Queries Qdrant for top-K visually similar tracklets."""
    query_filter = None
    if query.min_timestamp is not None:
        query_filter = Filter(
            must=[
                FieldCondition(key="timestamp", range=Range(gte=query.min_timestamp))
            ]
        )

    results = await qdrant_client.query_points(
        collection_name=APPEARANCE_COLLECTION,
        query=query.appearance_vector,
        query_filter=query_filter,
        limit=query.limit,
        with_payload=True,
    )
    return {
        "matches": [
            {
                "point_id": hit.id,
                "score": hit.score,
                "payload": hit.payload,
            }
            for hit in results.points
        ]
    }


@router.post("/merge")
async def merge_global_identity(payload: MatchRequest):
    """Dev 4 (Abhishek): Assigns a confirmed global_id to a local tracklet."""
    match_filter = Filter(
        must=[
            FieldCondition(key="camera_id", match=MatchValue(value=payload.camera_id)),
            FieldCondition(key="local_track_id", match=MatchValue(value=payload.local_track_id)),
        ]
    )
    await qdrant_client.set_payload(
        collection_name=APPEARANCE_COLLECTION,
        payload={
            "global_id": payload.global_id,
            "confidence_score": payload.confidence_score,
            "transition_time_seconds": payload.transition_time_seconds,
        },
        points=match_filter,
    )
    await update_live_location(
        identifier=payload.global_id,
        camera_id=payload.camera_id,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )
    return {
        "status": "merged",
        "camera_id": payload.camera_id,
        "local_track_id": payload.local_track_id,
        "global_id": payload.global_id,
    }


@router.get("/trajectory/{global_id}", response_model=TrajectoryResponse)
async def get_global_trajectory(global_id: str):
    """Dev 4 (Abhishek): Reconstructs chronological cross-camera trajectory for a global_id."""
    trajectory_filter = Filter(
        must=[
            FieldCondition(key="global_id", match=MatchValue(value=global_id)),
        ]
    )

    all_points = []
    next_offset = None
    while True:
        points, next_offset = await qdrant_client.scroll(
            collection_name=APPEARANCE_COLLECTION,
            scroll_filter=trajectory_filter,
            limit=1000,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        all_points.extend(points)
        if next_offset is None:
            break

    observations = [p.payload for p in all_points if p.payload]
    if not observations:
        raise HTTPException(
            status_code=404,
            detail=f"No trajectory observations found for global_id '{global_id}'.",
        )

    observations.sort(key=lambda obs: float(obs.get("timestamp", 0.0)))

    segments: List[TrajectorySegment] = []
    for obs in observations:
        cam_id = str(obs.get("camera_id"))
        track_id = int(obs.get("local_track_id"))
        ts = float(obs.get("timestamp", 0.0))

        if (
            segments
            and segments[-1].camera_id == cam_id
            and segments[-1].local_track_id == track_id
        ):
            segments[-1].exit_time = max(segments[-1].exit_time, ts)
            segments[-1].entry_time = min(segments[-1].entry_time, ts)
            segments[-1].observation_count += 1
        else:
            segments.append(
                TrajectorySegment(
                    camera_id=cam_id,
                    local_track_id=track_id,
                    entry_time=ts,
                    exit_time=ts,
                    observation_count=1,
                )
            )

    camera_sequence = [seg.camera_id for seg in segments]
    return TrajectoryResponse(
        global_id=global_id,
        camera_sequence=camera_sequence,
        total_observations=len(observations),
        segments=segments,
    )