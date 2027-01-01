from pydantic import BaseModel, Field


class SectorPredictionRequest(BaseModel):
    complaint_text: str = Field(
        ...,
        min_length=20,
        max_length=10000,
        description="Consumer complaint text"
    )


class SectorPredictionItem(BaseModel):
    sector_code: int
    sector_name: str
    decision_score: float


class SectorPredictionResponse(BaseModel):
    sector_code: int
    sector_name: str
    top_predictions: list[SectorPredictionItem]