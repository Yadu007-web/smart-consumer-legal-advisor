from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, ConfigDict


class MessageCreate(BaseModel):
    content: str = Field(
        min_length=1,
        max_length=10000
    )


class MessageResponse(BaseModel):
    id: int
    consultation_id: int
    sender_type: str
    content: str
    response_metadata: dict[str, Any] | None = None
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class RelatedConsultation(BaseModel):
    """An earlier consultation of the same user that cited shared sections."""

    consultation_id: int
    title: str
    message_id: int
    created_at: datetime | None = None
    answer: str
    shared_evidence_ids: list[str]


class ChatResponse(BaseModel):
    user_message: MessageResponse
    assistant_message: MessageResponse
    related_consultations: list[RelatedConsultation] = Field(
        default_factory=list
    )
