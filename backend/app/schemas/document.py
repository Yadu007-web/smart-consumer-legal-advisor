from datetime import datetime

from pydantic import BaseModel, ConfigDict


class DocumentResponse(BaseModel):
    id: int
    consultation_id: int | None
    original_filename: str
    file_type: str
    file_size: int
    processing_status: str
    uploaded_at: datetime

    model_config = ConfigDict(from_attributes=True)