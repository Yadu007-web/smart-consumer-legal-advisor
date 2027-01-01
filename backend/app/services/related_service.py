"""Find the current user's earlier consultations that cited the same sections.

Only consultations owned by ``user_id`` are searched, so one user's history is
never shown to another user. Matching is by shared cited evidence IDs, which
identifies the legal provisions an earlier answer relied on. It does not
compare complaint facts.
"""

from collections import defaultdict

from sqlalchemy.orm import Session

from backend.app.models.consultation import Consultation
from backend.app.models.consultation_source import ConsultationSource
from backend.app.models.message import Message

DEFAULT_MIN_SHARED = 2
DEFAULT_LIMIT = 3


def _is_general_guidance(evidence_id: str) -> bool:
    # General guidance is supplementary and would link unrelated cases.
    return evidence_id.upper().startswith("GENERALQA")


def find_related_consultations(
    db: Session,
    user_id: int,
    exclude_consultation_id: int,
    evidence_ids,
    *,
    min_shared: int = DEFAULT_MIN_SHARED,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """Return earlier assistant answers from this user that share sections.

    Each consultation appears at most once, using its best-matching answer.
    Results are ordered by number of shared sections, then most recent first.
    """

    current = {
        str(e) for e in evidence_ids
        if e and not _is_general_guidance(str(e))
    }
    if len(current) < min_shared:
        return []

    rows = (
        db.query(
            ConsultationSource.evidence_id,
            Message.id,
            Message.content,
            Message.created_at,
            Consultation.id,
            Consultation.title,
        )
        .join(Message, ConsultationSource.message_id == Message.id)
        .join(Consultation, Message.consultation_id == Consultation.id)
        .filter(
            Consultation.user_id == user_id,
            Consultation.id != exclude_consultation_id,
            Message.sender_type == "assistant",
            ConsultationSource.evidence_id.in_(current),
        )
        .all()
    )

    # Group shared evidence by assistant message.
    by_message = defaultdict(lambda: {"shared": set()})
    for evidence_id, message_id, content, created_at, cons_id, title in rows:
        entry = by_message[message_id]
        entry.setdefault("content", content)
        entry.setdefault("created_at", created_at)
        entry.setdefault("consultation_id", cons_id)
        entry.setdefault("title", title)
        entry["shared"].add(evidence_id)

    # Keep the best answer per consultation.
    best = {}
    for message_id, entry in by_message.items():
        if len(entry["shared"]) < min_shared:
            continue
        key = entry["consultation_id"]
        candidate = (len(entry["shared"]), entry["created_at"], message_id)
        if key not in best or candidate > best[key][0]:
            best[key] = (candidate, message_id, entry)

    ordered = sorted(best.values(), key=lambda item: item[0], reverse=True)

    results = []
    for _candidate, message_id, entry in ordered[:limit]:
        results.append({
            "consultation_id": entry["consultation_id"],
            "title": entry["title"],
            "message_id": message_id,
            "created_at": entry["created_at"],
            "answer": entry["content"],
            "shared_evidence_ids": sorted(entry["shared"]),
        })
    return results
