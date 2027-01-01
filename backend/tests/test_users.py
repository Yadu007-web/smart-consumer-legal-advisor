import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db


# Separate temporary database for testing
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
def client():
    Base.metadata.create_all(bind=engine)
    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=engine)


def test_user_registration(client):
    response = client.post(
        "/users/register",
        json={
            "full_name": "Test Consumer",
            "email": "test@example.com",
            "password": "TestPass123!",
            "phone": "9876543210"
        }
    )

    assert response.status_code == 201
    assert response.json()["email"] == "test@example.com"
    assert "password_hash" not in response.json()


def test_duplicate_email(client):
    user_data = {
        "full_name": "Test Consumer",
        "email": "duplicate@example.com",
        "password": "TestPass123!"
    }

    client.post("/users/register", json=user_data)

    response = client.post("/users/register", json=user_data)

    assert response.status_code == 409


def test_user_login(client):
    client.post(
        "/users/register",
        json={
            "full_name": "Test Consumer",
            "email": "login@example.com",
            "password": "TestPass123!"
        }
    )

    response = client.post(
        "/users/login",
        json={
            "email": "login@example.com",
            "password": "TestPass123!"
        }
    )

    assert response.status_code == 200
    assert "access_token" in response.json()


def test_invalid_login(client):
    response = client.post(
        "/users/login",
        json={
            "email": "unknown@example.com",
            "password": "WrongPassword123!"
        }
    )

    assert response.status_code == 401


def test_protected_profile_without_token(client):
    response = client.get("/users/me")

    assert response.status_code in (401, 403)

def test_authenticated_user_profile(client):
    client.post("/users/register", json={
        "full_name": "Profile User",
        "email": "profile@example.com",
        "password": "TestPass123!"
    })

    login = client.post("/users/login", json={
        "email": "profile@example.com",
        "password": "TestPass123!"
    })

    token = login.json()["access_token"]

    response = client.get(
        "/users/me",
        headers={"Authorization": f"Bearer {token}"}
    )

    assert response.status_code == 200
    assert response.json()["email"] == "profile@example.com"


def test_consumer_cannot_access_admin_route(client):
    client.post("/users/register", json={
        "full_name": "Consumer User",
        "email": "consumer@example.com",
        "password": "TestPass123!"
    })

    login = client.post("/users/login", json={
        "email": "consumer@example.com",
        "password": "TestPass123!"
    })

    token = login.json()["access_token"]

    response = client.get(
        "/users/admin-check",
        headers={"Authorization": f"Bearer {token}"}
    )

    assert response.status_code == 403


def test_invalid_token_rejected(client):
    response = client.get(
        "/users/me",
        headers={"Authorization": "Bearer invalid.token.value"}
    )

    assert response.status_code == 401