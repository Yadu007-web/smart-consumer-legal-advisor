from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    UploadFile,
    File,
    Form,
    status
)
from sqlalchemy.orm import Session

from backend.app.database import get_db
from backend.app.core.dependencies import get_current_user
from backend.app.models.user import User
import logging

import requests

from backend.app.schemas.document import DocumentResponse
from backend.app.schemas.summary_schema import DocumentSummary
from backend.app.services import document_service
from backend.app.services import document_summary_service


router = APIRouter(
    prefix="/documents",
    tags=["Documents"]
)

logger = logging.getLogger(__name__)


@router.post(
    "/",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED
)
async def upload_document(
    file: UploadFile = File(...),
    consultation_id: int | None = Form(default=None),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    content = await file.read(10 * 1024 * 1024 + 1)

    try:
        document = document_service.create_document(
            db=db,
            user=current_user,
            filename=file.filename or "",
            content=content,
            consultation_id=consultation_id
        )

        return document

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    finally:
        await file.close()


@router.get(
    "/",
    response_model=list[DocumentResponse]
)
def get_documents(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    return document_service.get_user_documents(
        db,
        current_user
    )


@router.get(
    "/{document_id}",
    response_model=DocumentResponse
)
def get_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    document = document_service.get_document_by_id(
        db,
        document_id,
        current_user
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    return document


@router.delete("/{document_id}")
def delete_document(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    deleted = document_service.delete_document(
        db,
        document_id,
        current_user
    )

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    return {"message": "Document deleted successfully"}


@router.post(
    "/{document_id}/summary",
    response_model=DocumentSummary
)
def create_document_summary(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """Summarise a PDF. A stored summary is returned without calling Groq."""

    try:
        return document_summary_service.get_or_create_summary(
            db,
            current_user,
            document_id
        )

    except LookupError:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except (RuntimeError, requests.RequestException) as error:
        logger.error("Document summary failed: %s", error)
        raise HTTPException(
            status_code=502,
            detail="The summary service is unavailable. Please try again."
        )


@router.get(
    "/{document_id}/summary",
    response_model=DocumentSummary
)
def get_document_summary(
    document_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    document = document_service.get_document_by_id(
        db,
        document_id,
        current_user
    )

    if document is None:
        raise HTTPException(
            status_code=404,
            detail="Document not found"
        )

    summary = document_summary_service.get_stored_summary(db, document)

    if summary is None:
        raise HTTPException(
            status_code=404,
            detail="No summary has been created for this document yet"
        )

    return summary
