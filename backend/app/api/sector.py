from fastapi import APIRouter, Depends, HTTPException, status

from backend.app.core.dependencies import get_current_user
from backend.app.ml.sector_classifier import predict_sector
from backend.app.schemas.sector import (
    SectorPredictionRequest,
    SectorPredictionResponse,
)

router = APIRouter(
    prefix="/ml",
    tags=["Machine Learning"]
)


@router.post(
    "/classify-sector",
    response_model=SectorPredictionResponse
)
def classify_complaint_sector(
    request: SectorPredictionRequest,
    current_user=Depends(get_current_user)
):
    try:
        result = predict_sector(request.complaint_text)
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error)
        )

    except FileNotFoundError:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Sector classification model is unavailable."
        )