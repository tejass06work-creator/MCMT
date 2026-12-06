import json
from typing import Optional, Dict, Any
import redis.asyncio as redis
from app.core.config import settings

redis_client = redis.from_url(settings.REDIS_URL, decode_responses=True)

LOCATION_PREFIX = "live_location:"
LOCATION_TTL_SECONDS = 86400  # Auto-expire after 24 hours


async def update_live_location(
    identifier: str,
    camera_id: str,
    timestamp: str,
    roll_number: Optional[str] = None,
) -> None:
    """Overwrites the target's latest location in Redis in O(1) time."""
    key = f"{LOCATION_PREFIX}{identifier.strip().lower()}"
    payload = {
        "student_name": identifier,
        "roll_number": roll_number,
        "last_known_location": camera_id,
        "timestamp": timestamp,
    }
    await redis_client.set(key, json.dumps(payload), ex=LOCATION_TTL_SECONDS)


async def get_live_location(identifier: str) -> Optional[Dict[str, Any]]:
    """Fetches the target's latest location from Redis."""
    key = f"{LOCATION_PREFIX}{identifier.strip().lower()}"
    raw = await redis_client.get(key)
    return json.loads(raw) if raw else None


async def get_all_live_locations() -> list[Dict[str, Any]]:
    """Fetches all active live locations (used in Phase 5 for DB flushing)."""
    locations = []
    async for key in redis_client.scan_iter(match=f"{LOCATION_PREFIX}*"):
        raw = await redis_client.get(key)
        if raw:
            locations.append(json.loads(raw))
    return locations