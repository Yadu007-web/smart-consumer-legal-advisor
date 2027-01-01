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

class ChatResponse(BaseModel):
    user_message: MessageResponse
    assistant_message: MessageResponse