from sqlalchemy import (
    Column,
    Integer,
    Float,
    String,
    ForeignKey,
    Index
)
from sqlalchemy.orm import relationship

from backend.app.database import Base


class ConsultationSource(Base):
    __tablename__ = "consultation_sources"

    id = Column(Integer, primary_key=True, index=True)

    message_id = Column(
        Integer,
        ForeignKey("messages.id"),
        nullable=False
    )

    # Exact evidence ID returned by the V8 retrieval pipeline.
    # Examples:
    # CPA_2019_S002_D037_C02
    # LM_PC_RULES_2011_R18_2_OFFICIAL
    evidence_id = Column(
        String(255),
        nullable=True,
        index=True
    )

    legal_source_id = Column(
        Integer,
        ForeignKey("legal_sources.id"),
        nullable=True
    )

    judgment_id = Column(
        Integer,
        ForeignKey("judgments.id"),
        nullable=True
    )

    relevance_score = Column(
        Float,
        nullable=True
    )

    message = relationship("Message")
    legal_source = relationship("LegalSource")
    judgment = relationship("Judgment")