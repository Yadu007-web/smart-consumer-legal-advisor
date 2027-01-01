import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db
from backend.app.core.dependencies import get_current_user
from backend.app.models.user import User
from backend.app.models.consultation import Consultation
from backend.app.core.security import hash_password


engine = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool
)

TestingSessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


def override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def setup_database():
    Base.metadata.create_all(bind=engine)

    db = TestingSessionLocal()

    user1 = User(
        full_name="Test User One",
        email="user1@test.com",
        password_hash=hash_password("password123"),
        role="consumer"
    )

    user2 = User(
        full_name="Test User Two",
        email="user2@test.com",
        password_hash=hash_password("password123"),
        role="consumer"
    )

    db.add_all([user1, user2])
    db.commit()

    db.refresh(user1)
    db.refresh(user2)

    consultation = Consultation(
        title="Test Consumer Complaint",
        user_id=user1.id
    )

    db.add(consultation)
    db.commit()
    db.refresh(consultation)

    yield db, user1, user2, consultation

    db.close()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client(setup_database):
    db, user1, user2, consultation = setup_database

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = lambda: user1

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_create_message(client, setup_database):
    db, user1, user2, consultation = setup_database

    response = client.post(
        f"/consultations/{consultation.id}/messages/",
        json={"content": "I purchased a defective mobile phone."}
    )

    assert response.status_code == 201
    assert response.json()["content"] == (
        "I purchased a defective mobile phone."
    )
    assert response.json()["sender_type"] == "user"


def test_get_messages(client, setup_database):
    db, user1, user2, consultation = setup_database

    client.post(
        f"/consultations/{consultation.id}/messages/",
        json={"content": "My product is defective."}
    )

    response = client.get(
        f"/consultations/{consultation.id}/messages/"
    )

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_messages_are_in_chronological_order(
    client,
    setup_database
):
    db, user1, user2, consultation = setup_database

    endpoint = f"/consultations/{consultation.id}/messages/"

    client.post(endpoint, json={"content": "First message"})
    client.post(endpoint, json={"content": "Second message"})

    response = client.get(endpoint)

    messages = response.json()

    assert messages[0]["content"] == "First message"
    assert messages[1]["content"] == "Second message"


def test_user_cannot_access_another_users_messages(
    setup_database
):
    db, user1, user2, consultation = setup_database

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = lambda: user2

    with TestClient(app) as test_client:
        response = test_client.get(
            f"/consultations/{consultation.id}/messages/"
        )

        assert response.status_code == 404

    app.dependency_overrides.clear()


def test_message_for_nonexistent_consultation(client):
    response = client.get(
        "/consultations/9999/messages/"
    )

    assert response.status_code == 404