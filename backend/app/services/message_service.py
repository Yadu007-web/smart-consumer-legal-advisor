from sqlalchemy.orm import Session

from backend.app.models.message import Message
from backend.app.models.consultation import Consultation
from backend.app.models.user import User
from backend.app.schemas.message import MessageCreate


def create_message(
    db: Session,
    consultation_id: int,
    message_data: MessageCreate,
    user: User
):
    consultation = (
        db.query(Consultation)
        .filter(
            Consultation.id == consultation_id,
            Consultation.user_id == user.id
        )
        .first()
    )

    if consultation is None:
        return None

    message = Message(
        consultation_id=consultation_id,
        sender_type="user",
        content=message_data.content
    )

    db.add(message)
    db.commit()
    db.refresh(message)

    return message


def get_consultation_messages(
    db: Session,
    consultation_id: int,
    user: User
):
    consultation = (
        db.query(Consultation)
        .filter(
            Consultation.id == consultation_id,
            Consultation.user_id == user.id
        )
        .first()
    )

    if consultation is None:
        return None

    return (
        db.query(Message)
        .filter(Message.consultation_id == consultation_id)
        .order_by(Message.created_at.asc(), Message.id.asc())
        .all()
    )