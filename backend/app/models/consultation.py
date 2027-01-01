from sqlalchemy import Column, Integer, String, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from backend.app.database import Base


class Consultation(Base):
    __tablename__ = "consultations"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    title = Column(String(200), nullable=False)

    status = Column(
        String(30),
        nullable=False,
        default="open"
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now()
    )

    # Relationship with User
    user = relationship(
        "User",
        back_populates="consultations"
    )

    messages = relationship(
    "Message",
    back_populates="consultation",
    cascade="all, delete-orphan"
    )

    documents = relationship(
    "Document",
    back_populates="consultation",
    cascade="all, delete-orphan"
    )