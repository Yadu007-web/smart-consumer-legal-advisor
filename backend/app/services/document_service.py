import io
import uuid
import zipfile

from pathlib import Path

from sqlalchemy.orm import Session

from backend.app.models.document import Document
from backend.app.models.consultation import Consultation
from backend.app.models.user import User


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Document storage directory
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

# Maximum file size: 10 MB
MAX_FILE_SIZE = 10 * 1024 * 1024

# Allowed extensions
ALLOWED_EXTENSIONS = {".pdf", ".docx", ".jpg", ".jpeg", ".png"}


def validate_document(filename: str, content: bytes):

    extension = Path(filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise ValueError("Only PDF, DOCX, JPG and PNG files are allowed")

    if not content:
        raise ValueError("Empty files cannot be uploaded")

    if len(content) > MAX_FILE_SIZE:
        raise ValueError("File size exceeds the 10 MB limit")

    # Validate PDF signature
    if extension == ".pdf":
        if not content.startswith(b"%PDF-"):
            raise ValueError("Invalid PDF file")

    # Validate image signatures (JPEG and PNG)
    elif extension in {".jpg", ".jpeg"}:
        if not content.startswith(b"\xff\xd8\xff"):
            raise ValueError("Invalid JPEG file")

    elif extension == ".png":
        if not content.startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError("Invalid PNG file")

    # Validate DOCX structure
    elif extension == ".docx":
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                names = set(archive.namelist())

                if (
                    "[Content_Types].xml" not in names
                    or "word/document.xml" not in names
                ):
                    raise ValueError("Invalid DOCX file")

                if len(names) > 1000:
                    raise ValueError("DOCX contains too many files")

                total_uncompressed = sum(
                    info.file_size for info in archive.infolist()
                )

                if total_uncompressed > 50 * 1024 * 1024:
                    raise ValueError("DOCX contents exceed the allowed size")

        except zipfile.BadZipFile:
            raise ValueError("Invalid DOCX file")

    return extension


def create_document(
    db: Session,
    user: User,
    filename: str,
    content: bytes,
    consultation_id: int | None = None
):

    extension = validate_document(filename, content)

    # Check consultation ownership
    if consultation_id is not None:
        consultation = (
            db.query(Consultation)
            .filter(
                Consultation.id == consultation_id,
                Consultation.user_id == user.id
            )
            .first()
        )

        if consultation is None:
            raise ValueError("Consultation not found")

    # Generate unique storage filename
    stored_filename = f"{uuid.uuid4().hex}{extension}"

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    file_path = UPLOAD_DIR / stored_filename

    try:
        # Save physical file
        file_path.write_bytes(content)

        # Save metadata in database
        document = Document(
            user_id=user.id,
            consultation_id=consultation_id,
            original_filename=Path(filename).name,
            stored_filename=stored_filename,
            file_type=extension.lstrip("."),
            file_size=len(content),
            processing_status="uploaded"
        )

        db.add(document)
        db.commit()
        db.refresh(document)

        return document

    except Exception:
        db.rollback()

        if file_path.exists():
            file_path.unlink()

        raise


def get_user_documents(db: Session, user: User):

    return (
        db.query(Document)
        .filter(Document.user_id == user.id)
        .order_by(Document.uploaded_at.desc())
        .all()
    )


def get_document_by_id(
    db: Session,
    document_id: int,
    user: User
):

    return (
        db.query(Document)
        .filter(
            Document.id == document_id,
            Document.user_id == user.id
        )
        .first()
    )


def delete_document(
    db: Session,
    document_id: int,
    user: User
):

    document = get_document_by_id(db, document_id, user)

    if document is None:
        return False

    file_path = UPLOAD_DIR / document.stored_filename

    db.delete(document)
    db.commit()

    if file_path.exists():
        file_path.unlink()

    return True