"""Past consumer-commission decisions on refund issues.

Cases come only from ``data/knowledge_base/court_cases/refund_cases_v1.json``.
Nothing is generated: a case can be returned only if it is in that file.
Each case is a reported decision, not binding precedent, and its outcome
depends on its own facts.
"""

import json
from datetime import date
from pathlib import Path

from backend.app.services import ai_service

ROOT = Path(__file__).resolve().parents[3]
CASES_PATH = (
    ROOT / "data" / "knowledge_base" / "court_cases" / "refund_cases_v1.json"
)

REQUIRED_FIELDS = (
    "case_id", "case_title", "court", "relief", "summary",
    "tags", "source_name", "source_url", "reported_date",
)

DEFAULT_LIMIT = 3

NOTE = (
    "These are past decisions reported in the news, not binding precedent. "
    "Each outcome depended on its own facts and evidence. Check the official "
    "order before relying on it."
)


def load_cases(path: Path = CASES_PATH) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        cases = json.load(f)

    if not isinstance(cases, list):
        raise ValueError("Court case file must be a JSON list.")

    seen = set()
    for case in cases:
        for field in REQUIRED_FIELDS:
            if not case.get(field):
                raise ValueError(
                    f"Case {case.get('case_id')!r} is missing {field!r}."
                )
        if case["case_id"] in seen:
            raise ValueError(f"Duplicate case_id {case['case_id']!r}.")
        seen.add(case["case_id"])
        if not case["source_url"].startswith("https://"):
            raise ValueError(
                f"Case {case['case_id']!r} needs an https source_url."
            )
    return cases


def _intent_tags(intent: dict) -> set[str]:
    tags = set()
    if intent.get("wrong_product_or_model"):
        tags.add("wrong_product")
    if intent.get("online_transaction"):
        tags.add("online")
    if intent.get("product_defect_issue"):
        tags.add("defect")
    if intent.get("service_issue"):
        tags.add("service")
    if intent.get("warranty_issue"):
        tags.add("warranty")
    return tags


def _sort_date(case: dict) -> date:
    raw = case.get("decision_date") or case.get("reported_date")
    try:
        return date.fromisoformat(raw)
    except (TypeError, ValueError):
        return date.min


def find_refund_cases(
    question: str,
    *,
    limit: int = DEFAULT_LIMIT,
    cases: list[dict] | None = None,
) -> list[dict]:
    """Return up to ``limit`` past decisions for a refund question.

    Returns an empty list when the complaint does not ask about a refund.
    Cases are ranked by how many of the complaint's issues they match, then
    by date (most recent first).
    """

    intent = ai_service.v8.detect_complaint_intents(question)
    if not intent.get("refund_requested"):
        return []

    wanted = _intent_tags(intent)
    pool = load_cases() if cases is None else cases

    scored = []
    for case in pool:
        overlap = len(wanted & set(case["tags"]))
        scored.append((overlap, _sort_date(case), case))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [case for _overlap, _d, case in scored[:limit]]
