from sqlalchemy import Column, Integer, String, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from backend.app.database import Base


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False
    )

    consultation_id = Column(
        Integer,
        ForeignKey("consultations.id"),
        nullable=True
    )

    original_filename = Column(
        String(255),
        nullable=False
    )

    stored_filename = Column(
        String(255),
        nullable=False,
        unique=True
    )

    file_type = Column(String(50), nullable=False)

    file_size = Column(Integer, nullable=False)

    processing_status = Column(
        String(30),
        nullable=False,
        default="uploaded"
    )

    uploaded_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    user = relationship("User", back_populates="documents")

    consultation = relationship(
        "Consultation",
        back_populates="documents"
    )

    extracted_information = relationship(
    "ExtractedInformation",
    back_populates="document",
    cascade="all, delete-orphan"
    )