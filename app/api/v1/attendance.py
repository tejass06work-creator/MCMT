import uuid
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from datetime import datetime, timezone
from qdrant_client.models import PointStruct
from app.redis.cache import update_live_location
from app.qdrant.client import qdrant_client, FACE_COLLECTION
from app.db.session import get_db
from app.db.models import Student, Attendance
from app.schemas.contracts import AttendanceRequest, FaceRegisterRequest, FaceSearchRequest
from pydantic import BaseModel

router = APIRouter()

# Temporary schema just for registration
class StudentRegister(BaseModel):
    name: str
    roll_number: str

@router.post("/register")
async def register_student(payload: StudentRegister, db: AsyncSession = Depends(get_db)):
    """Used to seed the database with a student before tracking begins."""
    existing = await db.execute(select(Student).where(Student.roll_number == payload.roll_number))
    if existing.scalars().first():
        raise HTTPException(status_code=400, detail="Student already registered")
        
    new_student = Student(name=payload.name, roll_number=payload.roll_number)
    db.add(new_student)
    await db.commit()
    return {"status": "success", "message": f"{payload.name} added to database."}

@router.post("/mark")
async def mark_attendance(payload: AttendanceRequest, db: AsyncSession = Depends(get_db)):
    """Vinuthna's face scanner posts to this endpoint to log attendance."""
    
    # 1. Verify the student exists
    result = await db.execute(select(Student).where(Student.roll_number == payload.student_roll_no))
    student = result.scalars().first()
    
    if not student:
        raise HTTPException(status_code=404, detail="Student roll number not found in database.")
    
    # 2. Convert Unix timestamp to UTC DateTime (naive for TIMESTAMP WITHOUT TIME ZONE)
    dt_aware = datetime.fromtimestamp(payload.timestamp, tz=timezone.utc)
    dt_object = dt_aware.replace(tzinfo=None)
    
    # 3. Log the attendance
    new_record = Attendance(
        student_roll_no=payload.student_roll_no,
        camera_id=payload.camera_id,
        confidence_score=payload.confidence_score,
        timestamp=dt_object
    )
    db.add(new_record)
    await db.commit()
    
    await update_live_location(
        identifier=student.name,
        camera_id=payload.camera_id,
        timestamp=dt_aware.isoformat(),
        roll_number=student.roll_number,
    )
    return {
        "status": "success", 
        "message": f"Attendance verified for {student.name} at {payload.camera_id}"
    }


@router.post("/face/register")
async def register_face_embedding(payload: FaceRegisterRequest):
    """Vinuthna: Registers a 512-D FaceNet vector into Qdrant's face_embeddings collection."""
    point_id = str(uuid.uuid4())
    point = PointStruct(
        id=point_id,
        vector=payload.face_vector,
        payload={
            "student_roll_no": payload.student_roll_no,
            "student_name": payload.student_name,
        },
    )
    await qdrant_client.upsert(
        collection_name=FACE_COLLECTION,
        points=[point],
    )
    return {
        "status": "registered",
        "point_id": point_id,
        "student_roll_no": payload.student_roll_no,
        "student_name": payload.student_name,
    }


@router.post("/face/search")
async def search_face_embedding(payload: FaceSearchRequest):
    """Vinuthna: Searches face_embeddings for the closest matching enrolled student."""
    results = await qdrant_client.query_points(
        collection_name=FACE_COLLECTION,
        query=payload.face_vector,
        score_threshold=payload.threshold,
        limit=payload.limit,
        with_payload=True,
    )
    return {
        "matches": [
            {
                "point_id": hit.id,
                "student_roll_no": (hit.payload or {}).get("student_roll_no"),
                "student_name": (hit.payload or {}).get("student_name"),
                "score": hit.score,
            }
            for hit in results.points
        ]
    }


@router.get("/logs")
async def get_attendance_logs(
    roll_number: Optional[str] = None,
    camera_id: Optional[str] = None,
    limit: int = Query(default=50, ge=1, le=500),
    db: AsyncSession = Depends(get_db),
):
    """Vinuthna: Returns attendance history joined with student profiles, ordered newest first."""
    stmt = (
        select(Attendance, Student)
        .join(Student, Attendance.student_roll_no == Student.roll_number)
        .order_by(Attendance.timestamp.desc())
        .limit(limit)
    )
    if roll_number:
        stmt = stmt.where(Student.roll_number == roll_number)
    if camera_id:
        stmt = stmt.where(Attendance.camera_id == camera_id)

    result = await db.execute(stmt)
    rows = result.all()

    return [
        {
            "student_name": student.name,
            "roll_number": student.roll_number,
            "camera_id": attendance.camera_id,
            "confidence_score": attendance.confidence_score,
            "timestamp": (
                attendance.timestamp.replace(tzinfo=timezone.utc).isoformat()
                if attendance.timestamp and attendance.timestamp.tzinfo is None
                else (attendance.timestamp.isoformat() if attendance.timestamp else None)
            ),
        }
        for attendance, student in rows
    ]


@router.get("/students")
async def list_students(db: AsyncSession = Depends(get_db)):
    """Returns all registered students ordered alphabetically by name."""
    result = await db.execute(select(Student).order_by(Student.name.asc()))
    students = result.scalars().all()
    return [
        {
            "roll_number": s.roll_number,
            "name": s.name,
        }
        for s in students
    ]