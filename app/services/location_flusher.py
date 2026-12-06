import asyncio
import logging
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.db.models import LiveLocation
from app.db.session import AsyncSessionLocal
from app.redis.cache import get_all_live_locations

logger = logging.getLogger(__name__)


def _parse_utc_datetime(raw_ts: Optional[str]) -> datetime:
    """Parse an ISO timestamp string into a timezone-aware UTC datetime."""
    if not raw_ts:
        return datetime.now(timezone.utc)
    try:
        normalized = raw_ts.replace("Z", "+00:00") if raw_ts.endswith("Z") else raw_ts
        dt = datetime.fromisoformat(normalized)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return datetime.now(timezone.utc)


async def flush_redis_locations_to_db() -> int:
    """Snapshot all live Redis locations and upsert them into PostgreSQL."""
    try:
        records = await get_all_live_locations()
        if not records:
            return 0

        now_utc = datetime.now(timezone.utc)
        deduped_rows: Dict[str, Dict[str, Any]] = {}

        for record in records:
            student_name = record.get("student_name")
            last_known_location = record.get("last_known_location")
            if not student_name or not last_known_location:
                continue

            identifier_key = str(student_name).strip().lower()
            last_seen_at = _parse_utc_datetime(record.get("timestamp"))
            existing = deduped_rows.get(identifier_key)
            if existing and existing["last_seen_at"] > last_seen_at:
                continue

            deduped_rows[identifier_key] = {
                "identifier_key": identifier_key,
                "student_name": str(student_name).strip(),
                "roll_number": record.get("roll_number"),
                "last_known_location": str(last_known_location),
                "last_seen_at": last_seen_at,
                "synced_at": now_utc,
            }

        if not deduped_rows:
            return 0

        rows = list(deduped_rows.values())
        stmt = pg_insert(LiveLocation).values(rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=[LiveLocation.identifier_key],
            set_={
                "student_name": stmt.excluded.student_name,
                "roll_number": func.coalesce(stmt.excluded.roll_number, LiveLocation.roll_number),
                "last_known_location": stmt.excluded.last_known_location,
                "last_seen_at": stmt.excluded.last_seen_at,
                "synced_at": stmt.excluded.synced_at,
            },
        )

        async with AsyncSessionLocal() as session:
            await session.execute(stmt)
            await session.commit()

        return len(rows)
    except Exception:
        logger.exception("Failed to flush Redis live locations to PostgreSQL")
        return 0


async def periodic_flush_loop(interval_seconds: int = 5) -> None:
    """Periodically flush Redis live locations into PostgreSQL until cancelled."""
    logger.info("Starting Redis-to-PostgreSQL live location flusher (interval=%ss)", interval_seconds)
    try:
        while True:
            await asyncio.sleep(interval_seconds)
            await flush_redis_locations_to_db()
    except asyncio.CancelledError:
        logger.info("Stopping Redis-to-PostgreSQL live location flusher")
        raise
