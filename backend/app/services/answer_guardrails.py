"""Deterministic post-generation checks for the legal answer.

The V8 system prompt asks the model to avoid several specific overreaches
(invented deadlines, outcome guarantees, unsupported refusal allegations,
mislabelled remedies). Prompt instructions alone are not enforced, so this
module flags those patterns in the generated text.

Checks are advisory: they return warnings and never alter the answer.
Each warning is stored with the response so reviewers can see it.
"""

import re

E_COMMERCE_GRIEVANCE_ID_PREFIX = "ECOM_2020_R04"
SECTION_39_ID_PREFIX = "CPA_2019_S039"

_TIMELINE = re.compile(
    r"\b48[\s-]*hours?\b|\bone[\s-]month\b|\b30 days\b|\bthirty days\b",
    re.IGNORECASE,
)
_PENALTY = re.compile(r"\bpenal(ty|ties)\b", re.IGNORECASE)
_AUTO_LIABLE = re.compile(
    r"\bautomatically (liable|responsible)\b", re.IGNORECASE
)
_GUARANTEE = re.compile(
    r"\b(will|would) (definitely |certainly )?(get|receive|be given) "
    r"(a |an |the )?(refund|replacement|compensation)\b"
    r"|\bguarantee[sd]?\b",
    re.IGNORECASE,
)
_REFUSAL = re.compile(r"\brefus(e|es|ed|al)\b|\bdenied\b|\bdeclined\b",
                      re.IGNORECASE)
_REFUSAL_IN_COMPLAINT = re.compile(
    r"\brefus|\breject|\bdenied\b|\bdeclin|\bnot accept|\bwill not\b",
    re.IGNORECASE,
)
_LAB_TEST = re.compile(r"\blaborator(y|ies)\b|\blab test", re.IGNORECASE)


def _answer_text(answer: dict) -> str:
    parts = list(answer.get("practical_steps", []))
    parts += [c.get("text", "") for c in answer.get("legal_claims", [])]
    parts += answer.get("missing_information", [])
    parts += answer.get("limitations", [])
    return "\n".join(str(p) for p in parts)


def check_answer(answer: dict, question: str, evidence: list) -> list[dict]:
    """Return advisory warnings for the generated answer.

    Each warning is ``{"code": str, "message": str}``. An empty list means
    none of the monitored patterns were found.
    """

    text = _answer_text(answer)
    evidence_ids = {str(item.get("chunk_id", "")) for item in evidence}
    warnings = []

    def has_prefix(prefix):
        return any(cid.startswith(prefix) for cid in evidence_ids)

    if _TIMELINE.search(text) and not has_prefix(E_COMMERCE_GRIEVANCE_ID_PREFIX):
        warnings.append({
            "code": "TIMELINE_WITHOUT_SUPPORT",
            "message": "A specific deadline is stated, but no Rule 4(5) "
                       "evidence was selected to support it.",
        })

    if _PENALTY.search(text) and has_prefix(SECTION_39_ID_PREFIX):
        warnings.append({
            "code": "SECTION_39_CALLED_PENALTY",
            "message": "Section 39 is described as a penalty. The supplied "
                       "text describes remedies, not penalties.",
        })

    if _AUTO_LIABLE.search(text):
        warnings.append({
            "code": "AUTOMATIC_LIABILITY",
            "message": "The answer says a party is automatically liable. "
                       "Liability depends on the facts and the evidence.",
        })

    if _GUARANTEE.search(text):
        warnings.append({
            "code": "OUTCOME_GUARANTEE",
            "message": "The answer uses guarantee-style wording about an "
                       "outcome. Outcomes are not guaranteed.",
        })

    if _REFUSAL.search(text) and not _REFUSAL_IN_COMPLAINT.search(question):
        warnings.append({
            "code": "REFUSAL_NOT_IN_COMPLAINT",
            "message": "The answer mentions a refusal, but the complaint "
                       "does not describe one.",
        })

    if _LAB_TEST.search(text) and not _LAB_TEST.search(question):
        warnings.append({
            "code": "LAB_TESTING_NOT_IN_FACTS",
            "message": "The answer mentions laboratory testing, which the "
                       "complaint does not raise.",
        })

    return warnings
