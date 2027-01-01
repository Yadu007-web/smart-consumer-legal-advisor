from sqlalchemy import Column, Integer, String, Text, Date
from sqlalchemy.orm import relationship

from backend.app.database import Base


class Judgment(Base):
    __tablename__ = "judgments"

    id = Column(Integer, primary_key=True, index=True)

    case_number = Column(
        String(100),
        nullable=True,
        index=True
    )

    court_name = Column(
        String(255),
        nullable=False
    )

    sector = Column(
        String(100),
        nullable=True
    )

    case_title = Column(
        String(500),
        nullable=True
    )

    judgment_date = Column(
        Date,
        nullable=True
    )

    summary = Column(
        Text,
        nullable=True
    )

    content = Column(
        Text,
        nullable=False
    )

    source_url = Column(
        String(500),
        nullable=True
    )