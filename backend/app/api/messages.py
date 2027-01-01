from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.core.dependencies import get_current_user

from backend.app.models.user import User
from backend.app.models.consultation import Consultation
from backend.app.models.message import Message
from backend.app.models.consultation_source import ConsultationSource

from backend.app.schemas.message import (
    MessageCreate,
    MessageResponse,
    ChatResponse
)

from backend.app.services import message_service
from backend.app.services.ai_service import generate_legal_response
from backend.app.services.related_service import find_related_consultations
from backend.app.services.court_case_service import find_refund_cases, NOTE as COURT_CASE_NOTE


router = APIRouter(
    prefix="/consultations/{consultation_id}/messages",
    tags=["Messages"]
)


def format_ai_answer(answer: dict) -> str:
    """Convert the structured AI response into readable message text."""

    sections = []

    practical_steps = answer.get("practical_steps", [])

    if practical_steps:
        sections.append("PRACTICAL STEPS")

        for index, step in enumerate(practical_steps, 1):
            sections.append(f"{index}. {step}")

    legal_claims = answer.get("legal_claims", [])

    if legal_claims:
        sections.append("\nLEGAL INFORMATION")

        for claim in legal_claims:
            sections.append(
                f"\n{claim.get('topic', 'Legal information')}\n"
                f"{claim.get('text', '')}"
            )

            evidence_ids = claim.get("evidence_ids", [])

            if evidence_ids:
                sections.append(
                    "Evidence: " + ", ".join(evidence_ids)
                )

    missing_information = answer.get("missing_information", [])

    if missing_information:
        sections.append("\nINFORMATION STILL REQUIRED")

        for item in missing_information:
            sections.append(f"- {item}")

    limitations = answer.get("limitations", [])

    if limitations:
        sections.append("\nIMPORTANT LIMITATIONS")

        for item in limitations:
            sections.append(f"- {item}")

    return "\n".join(sections)


@router.post(
    "/",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED
)
def create_message(
    consultation_id: int,
    message_data: MessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    message = message_service.create_message(
        db,
        consultation_id,
        message_data,
        current_user
    )

    if message is None:
        raise HTTPException(
            status_code=404,
            detail="Consultation not found"
        )

    return message


@router.get(
    "/",
    response_model=list[MessageResponse]
)
def get_messages(
    consultation_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    messages = message_service.get_consultation_messages(
        db,
        consultation_id,
        current_user
    )

    if messages is None:
        raise HTTPException(
            status_code=404,
            detail="Consultation not found"
        )

    return messages


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_201_CREATED
)
def chat_with_ai(
    consultation_id: int,
    message_data: MessageCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    # --------------------------------------------------------
    # STEP 1: VERIFY CONSULTATION OWNERSHIP
    # --------------------------------------------------------

    consultation = (
        db.query(Consultation)
        .filter(
            Consultation.id == consultation_id,
            Consultation.user_id == current_user.id
        )
        .first()
    )

    if consultation is None:
        raise HTTPException(
            status_code=404,
            detail="Consultation not found"
        )

    # --------------------------------------------------------
    # STEP 2: SAVE USER MESSAGE
    # --------------------------------------------------------

    user_message = Message(
        consultation_id=consultation_id,
        sender_type="user",
        content=message_data.content
    )

    db.add(user_message)
    db.commit()
    db.refresh(user_message)

    # --------------------------------------------------------
    # STEP 3: GENERATE AI RESPONSE
    # --------------------------------------------------------

    try:
        ai_result = generate_legal_response(
            message_data.content
        )

    except Exception as exc:
        print("AI generation failed:", repr(exc))

        raise HTTPException(
            status_code=503,
            detail=(
                "The AI legal assistance service is temporarily "
                "unavailable. Your message has been saved. "
                "Please try again later."
            )
        )

    # --------------------------------------------------------
    # STEP 3B: FIND THIS USER'S EARLIER RELATED CONSULTATIONS
    # --------------------------------------------------------
    # Computed before the new answer is saved, and limited to the
    # current user's other consultations.

    # Refund questions show past court decisions only, with no consultation
    # history. Other questions keep the related-consultation list.
    court_cases = find_refund_cases(message_data.content)
    if court_cases:
        related = []
    else:
        related = find_related_consultations(
            db,
            current_user.id,
            consultation_id,
            [item.get("chunk_id") for item in ai_result.get("evidence", [])],
        )

    # --------------------------------------------------------
    # STEP 4: FORMAT RESPONSE
    # --------------------------------------------------------

    answer = ai_result.get("answer", {})

    assistant_content = format_ai_answer(answer)

    # Store complete structured output for auditability.
    assistant_metadata = ai_result

    # --------------------------------------------------------
    # STEP 5: SAVE ASSISTANT MESSAGE
    # --------------------------------------------------------

    assistant_message = Message(
        consultation_id=consultation_id,
        sender_type="assistant",
        content=assistant_content,
        response_metadata=assistant_metadata
    )

    db.add(assistant_message)
    db.flush()

    # --------------------------------------------------------
    # STEP 6: SAVE EVIDENCE REFERENCES
    # --------------------------------------------------------

    for evidence in ai_result.get("evidence", []):

        evidence_id = evidence.get("chunk_id")

        if not evidence_id:
            continue

        score = evidence.get("multi_query_score")

        if score is None:
            score = evidence.get("rrf_score")

        try:
            relevance_score = (
                float(score) if score is not None else None
            )
        except (TypeError, ValueError):
            relevance_score = None

        source = ConsultationSource(
            message_id=assistant_message.id,
            evidence_id=evidence_id,
            legal_source_id=None,
            judgment_id=None,
            relevance_score=relevance_score
        )

        db.add(source)

    # Commit assistant message and evidence references together.
    db.commit()

    db.refresh(assistant_message)

    return ChatResponse(
        user_message=user_message,
        assistant_message=assistant_message,
        related_consultations=related,
        court_cases=court_cases,
        court_cases_note=COURT_CASE_NOTE if court_cases else None,
    )