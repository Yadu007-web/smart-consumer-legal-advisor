import json
from pathlib import Path

from backend.app.services import ai_service
from backend.app.api.messages import format_ai_answer

V8_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "test_retrieval_to_generation_interactive_corrected_v8_final.py"
)


def test_no_primary_marker_matches_frozen_v8_error_text():
    # If V8 ever changes this message, the API fallback must follow it.
    assert ai_service.NO_PRIMARY_SOURCE_MARKER in V8_PATH.read_text(encoding="utf-8")


def test_insufficient_source_response_is_safe_and_serialisable():
    response = ai_service._insufficient_source_response(
        question="I want to know my general rights.",
        queries=["I want to know my general rights."],
        fused_count=10,
        reranked_count=10,
        retrieval_details={},
        retrieval_time=0.1,
        reranking_time=0.2,
        total_seconds=0.5,
    )

    answer = response["answer"]
    assert answer["legal_claims"] == []
    assert response["evidence"] == []
    assert response["evidence_coverage"]["no_primary_source"] is True
    assert response["semantic_support_verified"] is False

    # Must be storable in the message metadata column.
    json.dumps(response)


def test_insufficient_source_answer_renders_in_chat_message():
    response = ai_service._insufficient_source_response(
        question="General question",
        queries=["General question"],
        fused_count=0,
        reranked_count=0,
        retrieval_details={},
        retrieval_time=0.0,
        reranking_time=0.0,
        total_seconds=0.0,
    )

    text = format_ai_answer(response["answer"])
    assert "PRACTICAL STEPS" in text
    assert "INFORMATION STILL REQUIRED" in text
    assert "IMPORTANT LIMITATIONS" in text
    assert "LEGAL INFORMATION" not in text
