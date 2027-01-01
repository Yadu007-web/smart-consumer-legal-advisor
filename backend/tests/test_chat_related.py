from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db
from backend.app.core.dependencies import get_current_user
from backend.app.core.security import hash_password
from backend.app.models.user import User
from backend.app.models.consultation import Consultation
from backend.app.models.message import Message
from backend.app.models.consultation_source import ConsultationSource
from backend.app.api import messages as messages_api

engine = create_engine(
    "sqlite://", connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
Session = sessionmaker(bind=engine)

SHARED = ["CPA_2019_S002_D010_C01", "CPA_2019_S039_C01"]


def _override_db():
    db = Session()
    try:
        yield db
    finally:
        db.close()


def _fake_ai(question):
    return {
        "answer": {
            "practical_steps": ["Keep the bill."],
            "legal_claims": [{
                "topic": "Defect",
                "text": "Possible defect.",
                "evidence_ids": list(SHARED),
            }],
            "missing_information": [],
            "limitations": [],
        },
        "evidence": [{"chunk_id": cid} for cid in SHARED],
    }


@pytest.fixture
def setup(monkeypatch):
    Base.metadata.create_all(bind=engine)
    db = Session()
    alice = User(full_name="Alice", email="alice@chat.test",
                 password_hash=hash_password("password123"), role="consumer")
    bob = User(full_name="Bob", email="bob@chat.test",
               password_hash=hash_password("password123"), role="consumer")
    db.add_all([alice, bob])
    db.commit()
    alice_id, bob_id = alice.id, bob.id

    current = Consultation(title="Mixer", user_id=alice_id)
    db.add(current)
    db.commit()
    current_id = current.id
    db.close()

    monkeypatch.setattr(messages_api, "generate_legal_response", _fake_ai)
    # The chat endpoint only reads current_user.id.
    current_user = SimpleNamespace(id=alice_id)
    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_current_user] = lambda: current_user

    yield {"alice_id": alice_id, "bob_id": bob_id, "current_id": current_id}

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def _seed_past(user_id, title, evidence_ids, answer_text):
    db = Session()
    cons = Consultation(title=title, user_id=user_id)
    db.add(cons)
    db.commit()
    msg = Message(consultation_id=cons.id, sender_type="assistant",
                  content=answer_text)
    db.add(msg)
    db.commit()
    for eid in evidence_ids:
        db.add(ConsultationSource(message_id=msg.id, evidence_id=eid))
    db.commit()
    db.close()


def _chat(current_id, text="My mixer stopped working."):
    url = "/consultations/" + str(current_id) + "/messages/chat"
    return TestClient(app).post(url, json={"content": text})


def test_chat_returns_own_related_consultation(setup):
    _seed_past(setup["alice_id"], "Fan", SHARED, "Fan answer")
    _seed_past(setup["bob_id"], "Bob's", SHARED, "Bob answer")

    response = _chat(setup["current_id"])

    assert response.status_code == 201
    related = response.json()["related_consultations"]
    assert [r["title"] for r in related] == ["Fan"]
    assert related[0]["answer"] == "Fan answer"
    assert sorted(related[0]["shared_evidence_ids"]) == sorted(SHARED)


def test_chat_with_no_history_returns_empty_list(setup):
    response = _chat(setup["current_id"])

    assert response.status_code == 201
    assert response.json()["related_consultations"] == []


def test_refund_question_returns_court_cases_and_no_consultation_history(setup):
    _seed_past(setup["alice_id"], "Fan", SHARED, "Fan answer")

    response = _chat(setup["current_id"],
                     "I bought a laptop online, got the wrong one and want a refund.")

    assert response.status_code == 201
    body = response.json()
    assert body["related_consultations"] == []
    assert len(body["court_cases"]) >= 1
    assert body["court_cases_note"]


def test_non_refund_question_has_no_court_cases(setup):
    response = _chat(setup["current_id"], "My mixer stopped working.")

    assert response.status_code == 201
    assert response.json()["court_cases"] == []
    assert response.json()["court_cases_note"] is None
