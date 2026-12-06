from sqlalchemy import Column, String, Integer, Float, ForeignKey, DateTime
from sqlalchemy.orm import declarative_base, relationship
from datetime import datetime, timezone

Base = declarative_base()

class Student(Base):
    __tablename__ = "students"
    
    roll_number = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False)
    
    # Relationship to link to their attendance records
    attendances = relationship("Attendance", back_populates="student")

class Attendance(Base):
    __tablename__ = "attendance"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    student_roll_no = Column(String, ForeignKey("students.roll_number"))
    camera_id = Column(String, nullable=False)
    confidence_score = Column(Float)
    timestamp = Column(DateTime, default=datetime.utcnow)

    student = relationship("Student", back_populates="attendances")


class LiveLocation(Base):
    __tablename__ = "live_locations"

    identifier_key = Column(String, primary_key=True, index=True)
    student_name = Column(String, nullable=False)
    roll_number = Column(String, nullable=True, index=True)
    last_known_location = Column(String, nullable=False)
    last_seen_at = Column(DateTime(timezone=True), nullable=False)
    synced_at = Column(DateTime(timezone=True), nullable=False, default=lambda: datetime.now(timezone.utc))