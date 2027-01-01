from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./smart_consumer_legal_advisor.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


def migrate_database():
    """
    Safely add AI integration columns to existing SQLite tables.
    Existing records and columns are preserved.
    """

    if engine.dialect.name != "sqlite":
        raise RuntimeError(
            "This migration is currently designed for SQLite only."
        )

    inspector = inspect(engine)

    with engine.begin() as connection:

        # Migration 1: messages.response_metadata
        if "messages" in inspector.get_table_names():
            message_columns = {
                column["name"]
                for column in inspector.get_columns("messages")
            }

            if "response_metadata" not in message_columns:
                connection.execute(
                    text(
                        "ALTER TABLE messages "
                        "ADD COLUMN response_metadata JSON"
                    )
                )

        # Migration 2: consultation_sources.evidence_id
        if "consultation_sources" in inspector.get_table_names():
            source_columns = {
                column["name"]
                for column in inspector.get_columns(
                    "consultation_sources"
                )
            }

            if "evidence_id" not in source_columns:
                connection.execute(
                    text(
                        "ALTER TABLE consultation_sources "
                        "ADD COLUMN evidence_id VARCHAR(255)"
                    )
                )

                connection.execute(
                    text(
                        "CREATE INDEX IF NOT EXISTS "
                        "ix_consultation_sources_evidence_id "
                        "ON consultation_sources (evidence_id)"
                    )
                )


def get_db():
    db = SessionLocal()

    try:
        yield db
    finally:
        db.close()