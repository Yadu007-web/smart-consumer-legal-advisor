import pytest

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database import Base
from backend.app.models import (
    User,
    Consultation,
    Message,
    Document,
    ExtractedInformation,
    LegalSource,
    Judgment,
    ConsultationSource
)


# Create an isolated in-memory test database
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


@pytest.fixture
def db():
    Base.metadata.create_all(bind=engine)

    session = TestingSessionLocal()

    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


def test_database_relationships(db):

    # 1. Create a user
    user = User(
        full_name="Test User",
        email="database@example.com",
        password_hash="hashed_password",
        role="consumer"
    )

    db.add(user)
    db.flush()

    # 2. Create a consultation
    consultation = Consultation(
        user_id=user.id,
        title="Defective Mobile Phone",
        status="open"
    )

    db.add(consultation)
    db.flush()

    # 3. Create a message
    message = Message(
        consultation_id=consultation.id,
        sender_type="consumer",
        content="My mobile phone stopped working."
    )

    db.add(message)
    db.flush()

    # 4. Create a document
    document = Document(
        user_id=user.id,
        consultation_id=consultation.id,
        original_filename="invoice.pdf",
        stored_filename="test_invoice_001.pdf",
        file_type="application/pdf",
        file_size=1024,
        processing_status="uploaded"
    )

    db.add(document)
    db.flush()

    # 5. Store extracted information
    extracted = ExtractedInformation(
        document_id=document.id,
        information_type="purchase_amount",
        extracted_value="45000",
        confidence=0.95
    )

    db.add(extracted)

    # 6. Create a legal source
    legal_source = LegalSource(
        title="Consumer Protection Act, 2019",
        source_type="Act",
        section_number="2",
        content="Test legal provision content."
    )

    db.add(legal_source)

    # 7. Create a judgment
    judgment = Judgment(
        case_number="TEST/001",
        court_name="District Consumer Commission",
        sector="Electronics",
        case_title="Test Consumer vs Test Seller",
        content="Test judgment content."
    )

    db.add(judgment)
    db.flush()

    # 8. Link the message to its supporting sources
    consultation_source = ConsultationSource(
        message_id=message.id,
        legal_source_id=legal_source.id,
        judgment_id=judgment.id,
        relevance_score=0.92
    )

    db.add(consultation_source)

    db.commit()

    # Verify database relationships

    assert consultation.user.id == user.id

    assert message.consultation.id == consultation.id

    assert document.user.id == user.id

    assert document.consultation.id == consultation.id

    assert extracted.document.id == document.id

    assert consultation_source.message.id == message.id

    assert consultation_source.legal_source.id == legal_source.id

    assert consultation_source.judgment.id == judgment.id