from sqlalchemy.orm import Session

from backend.app.models.consultation import Consultation
from backend.app.models.user import User
from backend.app.schemas.consultation import ConsultationCreate


def create_consultation(
    db: Session,
    consultation_data: ConsultationCreate,
    user: User
):
    consultation = Consultation(
        title=consultation_data.title,
        user_id=user.id
    )

    db.add(consultation)
    db.commit()
    db.refresh(consultation)

    return consultation


def get_user_consultations(db: Session, user: User):
    return (
        db.query(Consultation)
        .filter(Consultation.user_id == user.id)
        .order_by(Consultation.created_at.desc())
        .all()
    )


def get_consultation_by_id(
    db: Session,
    consultation_id: int,
    user: User
):
    return (
        db.query(Consultation)
        .filter(
            Consultation.id == consultation_id,
            Consultation.user_id == user.id
        )
        .first()
    )


def delete_consultation(
    db: Session,
    consultation_id: int,
    user: User
):
    consultation = get_consultation_by_id(
        db,
        consultation_id,
        user
    )

    if consultation is None:
        return False

    db.delete(consultation)
    db.commit()

    return True