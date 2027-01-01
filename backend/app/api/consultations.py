from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.core.dependencies import get_current_user
from backend.app.models.user import User
from backend.app.schemas.consultation import (
    ConsultationCreate,
    ConsultationResponse
)
from backend.app.services import consultation_service


router = APIRouter(
    prefix="/consultations",
    tags=["Consultations"]
)


@router.post(
    "/",
    response_model=ConsultationResponse,
    status_code=status.HTTP_201_CREATED
)
def create_consultation(
    consultation_data: ConsultationCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    return consultation_service.create_consultation(
        db,
        consultation_data,
        current_user
    )


@router.get(
    "/",
    response_model=list[ConsultationResponse]
)
def get_consultations(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    return consultation_service.get_user_consultations(
        db,
        current_user
    )


@router.get(
    "/{consultation_id}",
    response_model=ConsultationResponse
)
def get_consultation(
    consultation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    consultation = consultation_service.get_consultation_by_id(
        db,
        consultation_id,
        current_user
    )

    if consultation is None:
        raise HTTPException(
            status_code=404,
            detail="Consultation not found"
        )

    return consultation


@router.delete("/{consultation_id}")
def delete_consultation(
    consultation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    deleted = consultation_service.delete_consultation(
        db,
        consultation_id,
        current_user
    )

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Consultation not found"
        )

    return {"message": "Consultation deleted successfully"}