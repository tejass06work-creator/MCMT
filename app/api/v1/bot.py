from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select

from app.db.models import LiveLocation
from app.db.session import get_db
from app.redis.cache import get_all_live_locations, get_live_location, update_live_location
from app.schemas.contracts import BotQueryResponse

router = APIRouter()


@router.get("/location/{student_name}", response_model=BotQueryResponse)
async def query_student_location(student_name: str, db: AsyncSession = Depends(get_db)):
    """Dev 3 (Vinuthna): Telegram NLP bot queries a student's last known location."""
    record = await get_live_location(student_name)
    if record:
        return BotQueryResponse(
            student_name=record["student_name"],
            last_known_location=record["last_known_location"],
            timestamp=record["timestamp"],
            status="Found",
        )

    identifier_key = student_name.strip().lower()
    result = await db.execute(
        select(LiveLocation).where(LiveLocation.identifier_key == identifier_key)
    )
    db_record = result.scalars().first()
    if db_record:
        ts_iso = db_record.last_seen_at.isoformat()
        await update_live_location(
            identifier=db_record.student_name,
            camera_id=db_record.last_known_location,
            timestamp=ts_iso,
            roll_number=db_record.roll_number,
        )
        return BotQueryResponse(
            student_name=db_record.student_name,
            last_known_location=db_record.last_known_location,
            timestamp=ts_iso,
            status="Found",
        )

    raise HTTPException(
        status_code=404,
        detail=f"No recent tracking data found for '{student_name}'.",
    )


@router.get("/live")
async def list_all_live_locations():
    """Returns all currently active tracked identities from Redis."""
    records = await get_all_live_locations()
    return {"active_count": len(records), "locations": records}