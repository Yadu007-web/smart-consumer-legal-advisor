import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.database import Base
from backend.app.models.user import User
from backend.app.models.consultation import Consultation
from backend.app.models.message import Message
from backend.app.models.consultation_source import ConsultationSource
from backend.app.services.related_service import find_related_consultations
from backend.app.schemas.message import ChatResponse, RelatedConsultation


@pytest.fixture
def db():
    engine = create_engine("sqlite://")
    Base.metadata.create_all(bind=engine)
    session = sessionmaker(bind=engine)()
    yield session
    session.close()
    Base.metadata.drop_all(bind=engine)


def _user(db, email):
    user = User(full_name=email, email=email,
                password_hash="x", role="consumer")
    db.add(user)
    db.commit()
    db.refresh(user)
    return user


def _past_answer(db, user, title, evidence_ids, answer_text="Earlier answer"):
    consultation = Consultation(title=title, user_id=user.id)
    db.add(consultation)
    db.commit()
    db.refresh(consultation)
    message = Message(consultation_id=consultation.id,
                      sender_type="assistant", content=answer_text)
    db.add(message)
    db.commit()
    db.refresh(message)
    for evidence_id in evidence_ids:
        db.add(ConsultationSource(message_id=message.id,
                                  evidence_id=evidence_id))
    db.commit()
    return consultation, message


DEFECT_AND_REMEDY = ["CPA_2019_S002_D010_C01", "CPA_2019_S039_C01"]


def test_finds_own_earlier_consultation_with_shared_sections(db):
    alice = _user(db, "alice@test.com")
    past, _ = _past_answer(db, alice, "Fan defect", DEFECT_AND_REMEDY,
                           "Earlier fan answer")
    current = Consultation(title="Mixer defect", user_id=alice.id)
    db.add(current)
    db.commit()

    results = find_related_consultations(
        db, alice.id, current.id, DEFECT_AND_REMEDY)

    assert len(results) == 1
    assert results[0]["consultation_id"] == past.id
    assert results[0]["title"] == "Fan defect"
    assert results[0]["answer"] == "Earlier fan answer"
    assert results[0]["shared_evidence_ids"] == sorted(DEFECT_AND_REMEDY)


def test_never_returns_another_users_consultation(db):
    alice = _user(db, "alice@test.com")
    bob = _user(db, "bob@test.com")
    _past_answer(db, bob, "Bob's complaint", DEFECT_AND_REMEDY)
    current = Consultation(title="Alice now", user_id=alice.id)
    db.add(current)
    db.commit()

    assert find_related_consultations(
        db, alice.id, current.id, DEFECT_AND_REMEDY) == []


def test_requires_at_least_two_shared_sections(db):
    alice = _user(db, "alice@test.com")
    _past_answer(db, alice, "Only one overlap", ["CPA_2019_S039_C01"])
    current = Consultation(title="Now", user_id=alice.id)
    db.add(current)
    db.commit()

    assert find_related_consultations(
        db, alice.id, current.id, ["CPA_2019_S039_C01", "CPA_2019_S002_D020_C01"]
    ) == []


def test_general_guidance_does_not_create_matches(db):
    alice = _user(db, "alice@test.com")
    _past_answer(db, alice, "Guidance only",
                 ["GENERALQA_X_1", "GENERALQA_Y_2"])
    current = Consultation(title="Now", user_id=alice.id)
    db.add(current)
    db.commit()

    assert find_related_consultations(
        db, alice.id, current.id, ["GENERALQA_X_1", "GENERALQA_Y_2"]) == []


def test_excludes_the_current_consultation(db):
    alice = _user(db, "alice@test.com")
    current, _ = _past_answer(db, alice, "Same consultation", DEFECT_AND_REMEDY)

    assert find_related_consultations(
        db, alice.id, current.id, DEFECT_AND_REMEDY) == []


def test_one_entry_per_consultation_using_best_answer(db):
    alice = _user(db, "alice@test.com")
    past, _ = _past_answer(db, alice, "Two answers", DEFECT_AND_REMEDY)
    # A second, weaker answer in the same consultation.
    weaker = Message(consultation_id=past.id, sender_type="assistant",
                     content="Weaker follow-up")
    db.add(weaker)
    db.commit()
    db.refresh(weaker)
    db.add(ConsultationSource(message_id=weaker.id,
                              evidence_id="CPA_2019_S039_C01"))
    db.commit()
    current = Consultation(title="Now", user_id=alice.id)
    db.add(current)
    db.commit()

    results = find_related_consultations(
        db, alice.id, current.id, DEFECT_AND_REMEDY)

    assert len(results) == 1
    assert len(results[0]["shared_evidence_ids"]) == 2


def test_user_messages_are_not_used_as_past_answers(db):
    alice = _user(db, "alice@test.com")
    past = Consultation(title="Only user text", user_id=alice.id)
    db.add(past)
    db.commit()
    user_msg = Message(consultation_id=past.id, sender_type="user",
                       content="My complaint")
    db.add(user_msg)
    db.commit()
    db.refresh(user_msg)
    for evidence_id in DEFECT_AND_REMEDY:
        db.add(ConsultationSource(message_id=user_msg.id,
                                  evidence_id=evidence_id))
    db.commit()
    current = Consultation(title="Now", user_id=alice.id)
    db.add(current)
    db.commit()

    assert find_related_consultations(
        db, alice.id, current.id, DEFECT_AND_REMEDY) == []


def test_limit_and_ordering_most_shared_first(db):
    alice = _user(db, "alice@test.com")
    _past_answer(db, alice, "Two shared", DEFECT_AND_REMEDY)
    _past_answer(db, alice, "Three shared",
                 DEFECT_AND_REMEDY + ["CPA_2019_S002_D011_C01"])
    _past_answer(db, alice, "Also two", DEFECT_AND_REMEDY)
    current = Consultation(title="Now", user_id=alice.id)
    db.add(current)
    db.commit()

    results = find_related_consultations(
        db, alice.id, current.id,
        DEFECT_AND_REMEDY + ["CPA_2019_S002_D011_C01"], limit=2)

    assert len(results) == 2
    assert results[0]["title"] == "Three shared"


def test_chat_response_accepts_related_list():
    from datetime import datetime, timezone

    from backend.app.schemas.message import MessageResponse

    msg = MessageResponse(
        id=1, consultation_id=1, sender_type="user", content="x",
        created_at=datetime.now(timezone.utc),
    )
    related = RelatedConsultation(
        consultation_id=2, title="Earlier", message_id=3,
        answer="Earlier answer", shared_evidence_ids=["A", "B"],
    )
    response = ChatResponse(user_message=msg, assistant_message=msg,
                            related_consultations=[related])
    assert response.model_dump()["related_consultations"][0]["title"] == "Earlier"


def test_chat_response_defaults_to_empty_related_list():
    from datetime import datetime, timezone

    from backend.app.schemas.message import MessageResponse

    msg = MessageResponse(
        id=1, consultation_id=1, sender_type="user", content="x",
        created_at=datetime.now(timezone.utc),
    )
    assert ChatResponse(user_message=msg, assistant_message=msg).related_consultations == []
