import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Dict

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse
from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.v1 import attendance, bot, demo, tracking
from app.db.session import AsyncSessionLocal, engine
from app.qdrant.client import init_qdrant_collections, qdrant_client
from app.redis.cache import redis_client
from app.services.location_flusher import periodic_flush_loop

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_qdrant_collections()
    flusher_task = asyncio.create_task(periodic_flush_loop(interval_seconds=5))
    try:
        yield
    finally:
        flusher_task.cancel()
        try:
            await flusher_task
        except asyncio.CancelledError:
            pass
        await qdrant_client.close()
        await redis_client.aclose()
        await engine.dispose()


app = FastAPI(title="MCMT Tracking API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"status": "error", "detail": exc.detail},
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"status": "error", "detail": exc.errors()},
    )


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(request: Request, exc: SQLAlchemyError):
    logger.exception("Database error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=503,
        content={"status": "error", "detail": "Database service error or unavailable."},
    )


@app.exception_handler(RedisError)
async def redis_exception_handler(request: Request, exc: RedisError):
    logger.exception("Redis error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=503,
        content={"status": "error", "detail": "Cache service error or unavailable."},
    )


@app.exception_handler(UnexpectedResponse)
@app.exception_handler(ResponseHandlingException)
async def qdrant_exception_handler(request: Request, exc: Exception):
    logger.exception("Qdrant error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=503,
        content={"status": "error", "detail": "Vector database service error or unavailable."},
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={"status": "error", "detail": "Internal server error."},
    )


app.mount("/static", StaticFiles(directory="app/static"), name="static")

app.include_router(attendance.router, prefix="/api/v1/attendance", tags=["Attendance"])
app.include_router(tracking.router, prefix="/api/v1/tracking", tags=["Tracking & Re-ID"])
app.include_router(bot.router, prefix="/api/v1/bot", tags=["NLP Search Bot"])
app.include_router(demo.router, prefix="/api/v1/demo", tags=["Demo"])


@app.get("/")
async def root():
    return {"message": "MCMT Backend is live, boss."}


@app.get("/dashboard", include_in_schema=False)
async def dashboard():
    return FileResponse("app/static/dashboard.html")


@app.get("/health", tags=["Health"])
async def health_check():
    components: Dict[str, str] = {}
    all_healthy = True

    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        components["postgres"] = "healthy"
    except Exception as exc:
        all_healthy = False
        components["postgres"] = f"unhealthy: {type(exc).__name__}"

    try:
        await qdrant_client.get_collections()
        components["qdrant"] = "healthy"
    except Exception as exc:
        all_healthy = False
        components["qdrant"] = f"unhealthy: {type(exc).__name__}"

    try:
        await redis_client.ping()
        components["redis"] = "healthy"
    except Exception as exc:
        all_healthy = False
        components["redis"] = f"unhealthy: {type(exc).__name__}"

    status_code = 200 if all_healthy else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "healthy" if all_healthy else "degraded",
            "components": components,
        },
    )



@app.get("/health", tags=["Health"])
async def health_check():
    components: Dict[str, str] = {}
    all_healthy = True

    try:
        async with AsyncSessionLocal() as session:
            await session.execute(text("SELECT 1"))
        components["postgres"] = "healthy"
    except Exception as exc:
        all_healthy = False
        components["postgres"] = f"unhealthy: {type(exc).__name__}"

    try:
        await qdrant_client.get_collections()
        components["qdrant"] = "healthy"
    except Exception as exc:
        all_healthy = False
        components["qdrant"] = f"unhealthy: {type(exc).__name__}"

    try:
        await redis_client.ping()
        components["redis"] = "healthy"
    except Exception as exc:
        all_healthy = False
        components["redis"] = f"unhealthy: {type(exc).__name__}"

    status_code = 200 if all_healthy else 503
    return JSONResponse(
        status_code=status_code,
        content={
            "status": "healthy" if all_healthy else "degraded",
            "components": components,
        },
    )