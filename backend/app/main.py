from fastapi import FastAPI

from backend.app.database import (
    Base,
    engine,
    migrate_database
)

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

from backend.app.api.users import router as users_router
from backend.app.api.consultations import router as consultation_router
from backend.app.api.messages import router as message_router
from backend.app.api.documents import router as document_router
from backend.app.api import sector


# Create missing tables.
Base.metadata.create_all(bind=engine)

# Safely update existing SQLite tables.
migrate_database()


app = FastAPI(
    title="Smart Consumer Legal Advisor",
    description="AI-powered preliminary legal assistance for Indian consumers.",
    version="1.0.0"
)


app.include_router(users_router)
app.include_router(consultation_router)
app.include_router(message_router)
app.include_router(document_router)
app.include_router(sector.router)


@app.get("/")
def root():
    return {
        "message": "Smart Consumer Legal Advisor API is running",
        "status": "success"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "database": "connected"
    }