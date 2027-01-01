import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db
from backend.app.core.dependencies import get_current_user
from backend.app.models.user import User
from backend.app.core.security import hash_password


# Create an isolated in-memory test database
SQLALCHEMY_DATABASE_URL = "sqlite://"

engine = create_engine(
    SQLALCHEMY_DATABASE_URL,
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

    yield db, user1, user2

    db.close()
    Base.metadata.drop_all(bind=engine)


@pytest.fixture
def client(setup_database):
    db, user1, user2 = setup_database

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = lambda: user1

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_create_consultation(client):
    response = client.post(
        "/consultations/",
        json={"title": "Refund for defective product"}
    )

    assert response.status_code == 201
    assert response.json()["title"] == "Refund for defective product"


def test_get_consultations(client):
    client.post(
        "/consultations/",
        json={"title": "First complaint"}
    )

    response = client.get("/consultations/")

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_get_single_consultation(client):
    create_response = client.post(
        "/consultations/",
        json={"title": "Warranty rejection"}
    )

    consultation_id = create_response.json()["id"]

    response = client.get(
        f"/consultations/{consultation_id}"
    )

    assert response.status_code == 200
    assert response.json()["title"] == "Warranty rejection"


def test_delete_consultation(client):
    create_response = client.post(
        "/consultations/",
        json={"title": "Product replacement"}
    )

    consultation_id = create_response.json()["id"]

    response = client.delete(
        f"/consultations/{consultation_id}"
    )

    assert response.status_code == 200

    check_response = client.get(
        f"/consultations/{consultation_id}"
    )

    assert check_response.status_code == 404


def test_user_cannot_access_another_users_consultation(setup_database):
    db, user1, user2 = setup_database

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = lambda: user1

    with TestClient(app) as test_client:
        create_response = test_client.post(
            "/consultations/",
            json={"title": "Private complaint"}
        )

        consultation_id = create_response.json()["id"]

        # Switch authenticated user
        app.dependency_overrides[get_current_user] = lambda: user2

        response = test_client.get(
            f"/consultations/{consultation_id}"
        )

        assert response.status_code == 404

    app.dependency_overrides.clear()