import io
import zipfile

import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.main import app
from backend.app.database import Base, get_db
from backend.app.core.dependencies import get_current_user
from backend.app.models.user import User
from backend.app.models.document import Document
from backend.app.core.security import hash_password
from backend.app.services import document_service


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


def create_test_docx():
    buffer = io.BytesIO()

    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types></Types>")
        archive.writestr("word/document.xml", "<document></document>")

    return buffer.getvalue()


@pytest.fixture
def setup_database(tmp_path, monkeypatch):
    Base.metadata.create_all(bind=engine)

    monkeypatch.setattr(
        document_service,
        "UPLOAD_DIR",
        tmp_path / "uploads"
    )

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


def test_upload_pdf(client):
    response = client.post(
        "/documents/",
        files={
            "file": (
                "complaint.pdf",
                b"%PDF-1.4 test content",
                "application/pdf"
            )
        }
    )

    assert response.status_code == 201
    assert response.json()["original_filename"] == "complaint.pdf"
    assert response.json()["file_type"] == "pdf"


def test_upload_docx(client):
    docx_content = create_test_docx()

    response = client.post(
        "/documents/",
        files={
            "file": (
                "complaint.docx",
                docx_content,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
            )
        }
    )

    assert response.status_code == 201
    assert response.json()["file_type"] == "docx"


def test_reject_unsupported_file(client):
    response = client.post(
        "/documents/",
        files={
            "file": (
                "malicious.exe",
                b"test content",
                "application/octet-stream"
            )
        }
    )

    assert response.status_code == 400


def test_reject_large_file(client):
    large_content = b"%PDF-1.4" + (
        b"A" * (10 * 1024 * 1024)
    )

    response = client.post(
        "/documents/",
        files={
            "file": (
                "large.pdf",
                large_content,
                "application/pdf"
            )
        }
    )

    assert response.status_code == 400


def test_get_documents(client):
    client.post(
        "/documents/",
        files={
            "file": (
                "complaint.pdf",
                b"%PDF-1.4 test",
                "application/pdf"
            )
        }
    )

    response = client.get("/documents/")

    assert response.status_code == 200
    assert len(response.json()) == 1


def test_user_cannot_access_another_users_document(
    setup_database,
    monkeypatch
):
    db, user1, user2 = setup_database

    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_current_user] = lambda: user1

    with TestClient(app) as test_client:
        upload_response = test_client.post(
            "/documents/",
            files={
                "file": (
                    "private.pdf",
                    b"%PDF-1.4 private document",
                    "application/pdf"
                )
            }
        )

        document_id = upload_response.json()["id"]

        app.dependency_overrides[get_current_user] = lambda: user2

        response = test_client.get(
            f"/documents/{document_id}"
        )

        assert response.status_code == 404

    app.dependency_overrides.clear()


def test_delete_document(client, setup_database):
    db, user1, user2 = setup_database

    upload_response = client.post(
        "/documents/",
        files={
            "file": (
                "delete_me.pdf",
                b"%PDF-1.4 test",
                "application/pdf"
            )
        }
    )

    document_id = upload_response.json()["id"]

    document = db.query(Document).filter(
        Document.id == document_id
    ).first()

    file_path = document_service.UPLOAD_DIR / document.stored_filename

    assert file_path.exists()

    response = client.delete(
        f"/documents/{document_id}"
    )

    assert response.status_code == 200
    assert not file_path.exists()