from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    DateTime,
    ForeignKey,
    JSON
)
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from backend.app.database import Base


class Message(Base):
    __tablename__ = "messages"

    id = Column(Integer, primary_key=True, index=True)

    consultation_id = Column(
        Integer,
        ForeignKey("consultations.id"),
        nullable=False
    )

    sender_type = Column(String(20), nullable=False)

    content = Column(Text, nullable=False)

    response_metadata = Column(
        JSON,
        nullable=True
    )

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    consultation = relationship(
        "Consultation",
        back_populates="messages"
    )