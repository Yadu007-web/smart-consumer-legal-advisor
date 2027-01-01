from sqlalchemy import Column, Integer, String, Text, Float, DateTime, ForeignKey
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from backend.app.database import Base


class ExtractedInformation(Base):
    __tablename__ = "extracted_information"

    id = Column(Integer, primary_key=True, index=True)

    document_id = Column(
        Integer,
        ForeignKey("documents.id"),
        nullable=False
    )

    information_type = Column(
        String(100),
        nullable=False
    )

    extracted_value = Column(
        Text,
        nullable=False
    )

    confidence = Column(Float, nullable=True)

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now()
    )

    document = relationship(
        "Document",
        back_populates="extracted_information"
    )