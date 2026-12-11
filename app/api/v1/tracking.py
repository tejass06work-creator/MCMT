import math
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from qdrant_client.models import (
    FieldCondition,
    Filter,
    IsNullCondition,
    MatchValue,
    PayloadField,
    PointStruct,
    Range,
)

from app.qdrant.client import APPEARANCE_COLLECTION, qdrant_client
from app.redis.cache import LOCATION_PREFIX, get_live_location, redis_client, update_live_location
from app.schemas.contracts import (
    IdentityAnchorRequest,
    MatchRequest,
    TrackletPayload,
    TrajectoryResponse,
    TrajectorySegment,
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
async def get_unassociated_tracklets(
    since_timestamp: float = 0.0,
    limit: int = 100,
    include_vectors: bool = False,
):
    """Dev 4 (Abhishek): Fetches recent tracklets that do not have a global_id yet."""
    scroll_filter = Filter(
        must=[
            FieldCondition(key="timestamp", range=Range(gte=since_timestamp)),
            IsNullCondition(is_null=PayloadField(key="global_id")),
        ]
    )
    points, _ = await qdrant_client.scroll(
        collection_name=APPEARANCE_COLLECTION,
        scroll_filter=scroll_filter,
        limit=limit,
        with_payload=True,
        with_vectors=include_vectors,
    )
    unassociated = []
    for p in points:
        if not p.payload or p.payload.get("global_id") is not None:
            continue
        item: Dict[str, Any] = {
            "point_id": p.id,
            "payload": p.payload,
        }
        if include_vectors:
            item["vector"] = p.vector
        unassociated.append(item)
    return {"count": len(unassociated), "tracklets": unassociated}


@router.get("/gallery")
async def get_active_gallery(since_timestamp: float = 0.0):
    """Dev 4 (Abhishek): Returns aggregated global identity centroids and last-seen metadata."""
    gallery_filter = Filter(
        must=[
            FieldCondition(key="timestamp", range=Range(gte=since_timestamp)),
        ],
        must_not=[
            IsNullCondition(is_null=PayloadField(key="global_id")),
        ],
    )

    all_points = []
    next_offset = None
    while True:
        points, next_offset = await qdrant_client.scroll(
            collection_name=APPEARANCE_COLLECTION,
            scroll_filter=gallery_filter,
            limit=1000,
            offset=next_offset,
            with_payload=True,
            with_vectors=True,
        )
        all_points.extend(points)
        if next_offset is None:
            break

    grouped: Dict[str, Dict[str, Any]] = {}
    for p in all_points:
        payload = p.payload or {}
        global_id = payload.get("global_id")
        if not global_id:
            continue
        ts = float(payload.get("timestamp", 0.0))
        cam_id = str(payload.get("camera_id", ""))
        vec = p.vector

        entry = grouped.get(global_id)
        if entry is None:
            entry = {
                "global_id": str(global_id),
                "last_camera_id": cam_id,
                "first_seen": ts,
                "last_seen": ts,
                "observation_count": 0,
                "_vec_sum": None,
            }
            grouped[global_id] = entry

        entry["observation_count"] += 1
        if ts < entry["first_seen"]:
            entry["first_seen"] = ts
        if ts >= entry["last_seen"]:
            entry["last_seen"] = ts
            entry["last_camera_id"] = cam_id

        if isinstance(vec, list) and len(vec) == 256:
            if entry["_vec_sum"] is None:
                entry["_vec_sum"] = [float(x) for x in vec]
            else:
                vec_sum = entry["_vec_sum"]
                for i, val in enumerate(vec):
                    vec_sum[i] += float(val)

    identities = []
    for entry in grouped.values():
        vec_sum = entry.pop("_vec_sum")
        if vec_sum is not None:
            norm = math.sqrt(sum(v * v for v in vec_sum))
            centroid = [v / norm for v in vec_sum] if norm > 0 else vec_sum
        else:
            centroid = []
        entry["centroid_vector"] = centroid
        identities.append(entry)

    identities.sort(key=lambda item: item["last_seen"], reverse=True)
    return {"count": len(identities), "identities": identities}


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
    """Dev 4 (Abhishek): Assigns a confirmed global_id to every frame point of a local tracklet."""
    match_filter = Filter(
        must=[
            FieldCondition(key="camera_id", match=MatchValue(value=payload.camera_id)),
            FieldCondition(key="local_track_id", match=MatchValue(value=payload.local_track_id)),
        ]
    )

    # Determine the tracklet's latest timestamp before updating Redis
    latest_ts: Optional[float] = None
    next_offset = None
    while True:
        points, next_offset = await qdrant_client.scroll(
            collection_name=APPEARANCE_COLLECTION,
            scroll_filter=match_filter,
            limit=1000,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            if p.payload and p.payload.get("timestamp") is not None:
                ts_val = float(p.payload["timestamp"])
                if latest_ts is None or ts_val > latest_ts:
                    latest_ts = ts_val
        if next_offset is None:
            break

    await qdrant_client.set_payload(
        collection_name=APPEARANCE_COLLECTION,
        payload={
            "global_id": payload.global_id,
            "confidence_score": payload.confidence_score,
            "transition_time_seconds": payload.transition_time_seconds,
        },
        points=match_filter,
    )

    if latest_ts is not None:
        ts_iso = datetime.fromtimestamp(latest_ts, tz=timezone.utc).isoformat()
    else:
        ts_iso = datetime.now(timezone.utc).isoformat()

    existing_loc = await get_live_location(payload.global_id)
    existing_roll = existing_loc.get("roll_number") if existing_loc else None

    await update_live_location(
        identifier=payload.global_id,
        camera_id=payload.camera_id,
        timestamp=ts_iso,
        roll_number=existing_roll,
    )
    return {
        "status": "merged",
        "camera_id": payload.camera_id,
        "local_track_id": payload.local_track_id,
        "global_id": payload.global_id,
    }


@router.post("/anchor")
async def anchor_identity(payload: IdentityAnchorRequest):
    """Dev 3 + Dev 4 bridge: Promotes an unassociated or provisional GID_* tracklet to a student's name."""
    window_filter = Filter(
        must=[
            FieldCondition(key="camera_id", match=MatchValue(value=payload.camera_id)),
            FieldCondition(
                key="timestamp",
                range=Range(
                    gte=payload.timestamp - payload.window_seconds,
                    lte=payload.timestamp + payload.window_seconds,
                ),
            ),
        ]
    )

    window_points = []
    next_offset = None
    while True:
        pts, next_offset = await qdrant_client.scroll(
            collection_name=APPEARANCE_COLLECTION,
            scroll_filter=window_filter,
            limit=1000,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        window_points.extend(pts)
        if next_offset is None:
            break

    candidates = [
        p
        for p in window_points
        if p.payload
        and (
            p.payload.get("global_id") is None
            or str(p.payload.get("global_id")).startswith("GID_")
        )
    ]

    if not candidates:
        return {
            "status": "no_matching_tracklet",
            "global_id": payload.student_name,
            "previous_global_id": None,
            "updated_points": 0,
        }

    if payload.face_bbox and len(payload.face_bbox) == 4:
        fx1, fy1, fx2, fy2 = (float(v) for v in payload.face_bbox)
        cx = (fx1 + fx2) / 2.0
        cy = (fy1 + fy2) / 2.0
        face_area = max(1.0, max(0.0, fx2 - fx1) * max(0.0, fy2 - fy1))

        def _candidate_rank(p) -> tuple[int, float, float]:
            dt = abs(float(p.payload.get("timestamp", 0.0)) - payload.timestamp)
            pb = p.payload.get("bbox")
            if not isinstance(pb, (list, tuple)) or len(pb) != 4:
                return (1, 0.0, dt)
            px1, py1, px2, py2 = (float(v) for v in pb)
            contains = 0 if (px1 <= cx <= px2 and py1 <= cy <= py2) else 1
            inter_w = max(0.0, min(px2, fx2) - max(px1, fx1))
            inter_h = max(0.0, min(py2, fy2) - max(py1, fy1))
            iof = (inter_w * inter_h) / face_area
            return (contains, -round(iof, 6), dt)

        chosen = min(candidates, key=_candidate_rank)
    else:
        chosen = min(
            candidates,
            key=lambda p: abs(float(p.payload.get("timestamp", 0.0)) - payload.timestamp),
        )
    old_gid = chosen.payload.get("global_id")
    chosen_local_track_id = int(chosen.payload["local_track_id"])

    if old_gid is not None:
        old_gid = str(old_gid)
        relabel_filter = Filter(
            must=[FieldCondition(key="global_id", match=MatchValue(value=old_gid))]
        )
    else:
        relabel_filter = Filter(
            must=[
                FieldCondition(key="camera_id", match=MatchValue(value=payload.camera_id)),
                FieldCondition(key="local_track_id", match=MatchValue(value=chosen_local_track_id)),
            ]
        )

    matched_points = []
    next_offset = None
    while True:
        pts, next_offset = await qdrant_client.scroll(
            collection_name=APPEARANCE_COLLECTION,
            scroll_filter=relabel_filter,
            limit=1000,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        matched_points.extend(pts)
        if next_offset is None:
            break

    updated_points = len(matched_points)
    latest_cam = payload.camera_id
    latest_ts: Optional[float] = None
    for p in matched_points:
        p_payload = p.payload or {}
        ts_val = p_payload.get("timestamp")
        if ts_val is not None:
            ts_f = float(ts_val)
            if latest_ts is None or ts_f >= latest_ts:
                latest_ts = ts_f
                latest_cam = str(p_payload.get("camera_id", payload.camera_id))

    await qdrant_client.set_payload(
        collection_name=APPEARANCE_COLLECTION,
        payload={"global_id": payload.student_name},
        points=relabel_filter,
    )

    if old_gid is not None:
        await redis_client.delete(f"{LOCATION_PREFIX}{old_gid.strip().lower()}")

    ts_iso = (
        datetime.fromtimestamp(latest_ts, tz=timezone.utc).isoformat()
        if latest_ts is not None
        else datetime.fromtimestamp(payload.timestamp, tz=timezone.utc).isoformat()
    )
    existing_loc = await get_live_location(payload.student_name)
    roll_no = payload.student_roll_no or (existing_loc.get("roll_number") if existing_loc else None)

    await update_live_location(
        identifier=payload.student_name,
        camera_id=latest_cam,
        timestamp=ts_iso,
        roll_number=roll_no,
    )

    return {
        "status": "anchored",
        "global_id": payload.student_name,
        "previous_global_id": old_gid,
        "updated_points": updated_points,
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