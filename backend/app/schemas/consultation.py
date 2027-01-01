from datetime import datetime

from pydantic import BaseModel, Field, ConfigDict


class ConsultationCreate(BaseModel):
    title: str = Field(min_length=3, max_length=200)


class ConsultationResponse(BaseModel):
    id: int
    title: str
    status: str
    created_at: datetime
    updated_at: datetime | None = None

    model_config = ConfigDict(from_attributes=True)