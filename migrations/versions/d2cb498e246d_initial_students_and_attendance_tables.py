"""Initial Students and Attendance tables

Revision ID: d2cb498e246d
Revises: 
Create Date: 2026-12-05 15:16:54.851930

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'd2cb498e246d'
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "students",
        sa.Column("roll_number", sa.String(), nullable=False),
        sa.Column("name", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("roll_number"),
    )
    op.create_index(op.f("ix_students_roll_number"), "students", ["roll_number"], unique=False)
    op.create_table(
        "attendance",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("student_roll_no", sa.String(), nullable=True),
        sa.Column("camera_id", sa.String(), nullable=False),
        sa.Column("confidence_score", sa.Float(), nullable=True),
        sa.Column("timestamp", sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(["student_roll_no"], ["students.roll_number"]),
        sa.PrimaryKeyConstraint("id"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table("attendance")
    op.drop_index(op.f("ix_students_roll_number"), table_name="students")
    op.drop_table("students")
