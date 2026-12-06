import asyncio
import logging
import math
import uuid
from datetime import datetime, timezone
from typing import Optional, Set

from fastapi import APIRouter, Body
from pydantic import BaseModel
from qdrant_client.models import FieldCondition, Filter, MatchValue, PointStruct
from sqlalchemy.future import select

from app.db.models import Attendance, Student
from app.db.session import AsyncSessionLocal
from app.qdrant.client import APPEARANCE_COLLECTION, qdrant_client
from app.redis.cache import update_live_location

logger = logging.getLogger(__name__)

router = APIRouter()
_active_demo_tasks: Set[asyncio.Task] = set()


class DemoSimulateRequest(BaseModel):
    student_name: str = "Arjun"
    roll_number: str = "1BY24A9999"


def _mock_appearance_vector(seed: float = 2.1) -> list[float]:
    raw = [math.sin((i + 1) * 0.13 + seed) + 1.5 for i in range(256)]
    norm = math.sqrt(sum(v * v for v in raw))
    return [round(v / norm, 6) for v in raw]


async def _push_and_merge_hop(
    camera_id: str,
    local_track_id: int,
    bbox: list[int],
    appearance_vector: list[float],
    global_id: str,
    roll_number: str,
    confidence_score: float,
    transition_time_seconds: int,
) -> None:
    now_dt = datetime.now(timezone.utc)
    base_ts = now_dt.timestamp()

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=appearance_vector,
            payload={
                "camera_id": camera_id,
                "local_track_id": local_track_id,
                "timestamp": base_ts + frame_idx * 0.8,
                "bbox": bbox,
                "global_id": None,
            },
        )
        for frame_idx in range(2)
    ]
    await qdrant_client.upsert(collection_name=APPEARANCE_COLLECTION, points=points)

    match_filter = Filter(
        must=[
            FieldCondition(key="camera_id", match=MatchValue(value=camera_id)),
            FieldCondition(key="local_track_id", match=MatchValue(value=local_track_id)),
        ]
    )
    await qdrant_client.set_payload(
        collection_name=APPEARANCE_COLLECTION,
        payload={
            "global_id": global_id,
            "confidence_score": confidence_score,
            "transition_time_seconds": transition_time_seconds,
        },
        points=match_filter,
    )
    await update_live_location(
        identifier=global_id,
        camera_id=camera_id,
        timestamp=now_dt.isoformat(),
        roll_number=roll_number,
    )


async def _run_campus_walk_simulation(student_name: str, roll_number: str) -> None:
    try:
        appearance_vec = _mock_appearance_vector()

        # Clear prior demo trajectory points for this student so repeated demos stay crisp
        await qdrant_client.delete(
            collection_name=APPEARANCE_COLLECTION,
            points_selector=Filter(
                must=[FieldCondition(key="global_id", match=MatchValue(value=student_name))]
            ),
        )

        # t = 0s: Ensure student exists & log attendance at Cam_01_Classroom
        now_dt = datetime.now(timezone.utc)
        async with AsyncSessionLocal() as db:
            existing = await db.execute(
                select(Student).where(Student.roll_number == roll_number)
            )
            student = existing.scalars().first()
            if not student:
                db.add(Student(roll_number=roll_number, name=student_name))
                await db.flush()

            db.add(
                Attendance(
                    student_roll_no=roll_number,
                    camera_id="Cam_01_Classroom",
                    confidence_score=0.96,
                    timestamp=now_dt.replace(tzinfo=None),
                )
            )
            await db.commit()

        await _push_and_merge_hop(
            camera_id="Cam_01_Classroom",
            local_track_id=101,
            bbox=[100, 140, 260, 520],
            appearance_vector=appearance_vec,
            global_id=student_name,
            roll_number=roll_number,
            confidence_score=0.96,
            transition_time_seconds=0,
        )

        # t = 2.5s: Corridor
        await asyncio.sleep(2.5)
        await _push_and_merge_hop(
            camera_id="Cam_02_Corridor",
            local_track_id=202,
            bbox=[150, 160, 310, 540],
            appearance_vector=appearance_vec,
            global_id=student_name,
            roll_number=roll_number,
            confidence_score=0.93,
            transition_time_seconds=45,
        )

        # t = 5.0s: Cafeteria
        await asyncio.sleep(2.5)
        await _push_and_merge_hop(
            camera_id="Cam_03_Cafeteria",
            local_track_id=303,
            bbox=[210, 180, 380, 560],
            appearance_vector=appearance_vec,
            global_id=student_name,
            roll_number=roll_number,
            confidence_score=0.94,
            transition_time_seconds=60,
        )
        logger.info("Live demo simulation completed for %s (%s)", student_name, roll_number)
    except asyncio.CancelledError:
        logger.info("Live demo simulation cancelled for %s", student_name)
        raise
    except Exception:
        logger.exception("Live demo simulation failed for %s", student_name)


@router.post("/simulate")
async def trigger_demo_simulation(
    payload: Optional[DemoSimulateRequest] = Body(default=None),
):
    """Triggers a 5-second live 3-camera campus walk simulation for dashboard demos."""
    req = payload or DemoSimulateRequest()
    task = asyncio.create_task(
        _run_campus_walk_simulation(
            student_name=req.student_name.strip() or "Arjun",
            roll_number=req.roll_number.strip() or "1BY24A9999",
        )
    )
    _active_demo_tasks.add(task)
    task.add_done_callback(_active_demo_tasks.discard)
    return {
        "status": "simulation_started",
        "student_name": req.student_name,
    }
