"""Deterministic post-generation checks for the legal answer.

The V8 system prompt asks the model to avoid several specific overreaches
(invented deadlines, outcome guarantees, unsupported refusal allegations,
mislabelled remedies). Prompt instructions alone are not enforced, so this
module flags those patterns in the generated text.

Checks work sentence by sentence and are advisory: they return warnings with
the matching sentence (an excerpt) and never alter the answer.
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
# "guaranteed" as an outcome, or a will-receive promise. The bare word
# "guarantee" is excluded because the statute defines warranty as a
# "warranty or guarantee".
_GUARANTEE = re.compile(
    r"\bguaranteed\b|\bwe guarantee\b"
    r"|\b(will|would) (definitely |certainly )?(get|receive|be given) "
    r"(a |an |the )?(refund|replacement|compensation)\b",
    re.IGNORECASE,
)
_REFUSAL = re.compile(r"\brefus(e|es|ed|al)\b|\bdenied\b|\bdeclined\b",
                      re.IGNORECASE)
_REFUSAL_IN_COMPLAINT = re.compile(
    r"\brefus|\breject|\bdenied\b|\bdeclin|\bnot accept|\bwill not\b",
    re.IGNORECASE,
)
# Conditional wording means the sentence describes a possibility, not a fact.
_CONDITIONAL = re.compile(
    r"\b(if|may|might|could|whether|where|unless|should)\b", re.IGNORECASE
)
# Negation shortly before a match means the sentence denies the issue
# (e.g. "not guaranteed", "does not specify penalties", "no allegation of
# refusal ... is proven"), so the match is not an assertion.
_NEGATION_BEFORE = re.compile(
    r"\b(not|no|never|nor|neither|none|without|cannot|unproven|unless)\b"
    r"|n't\b",
    re.IGNORECASE,
)
_ESTABLISHED_VIOLATION = re.compile(
    r"\b(amounts to|constitutes|constituted) (a |an )?"
    r"(breach|violation|unfair trade practice|deficiency in service)\b"
    r"|\bis (a |an )?(breach|violation) of\b",
    re.IGNORECASE,
)


def _negated_before(sentence: str, match) -> bool:
    window = sentence[max(0, match.start() - 60):match.start()]
    return bool(_NEGATION_BEFORE.search(window))


_LAB_TEST = re.compile(r"\blaborator(y|ies)\b|\blab test", re.IGNORECASE)
_NEGATED_LAB = re.compile(
    r"\b(no|not|without|neither|nor|does not|do not|is not|need not)\b",
    re.IGNORECASE,
)


def _sentences(answer: dict) -> list[str]:
    parts = list(answer.get("practical_steps", []))
    parts += [c.get("text", "") for c in answer.get("legal_claims", [])]
    parts += answer.get("missing_information", [])
    parts += answer.get("limitations", [])
    sentences = []
    for part in parts:
        for piece in re.split(r"(?<=[.!?])\s+|\n+", str(part)):
            piece = piece.strip()
            if piece:
                sentences.append(piece)
    return sentences


def check_answer(answer: dict, question: str, evidence: list) -> list[dict]:
    """Return advisory warnings for the generated answer.

    Each warning is ``{"code", "message", "excerpt"}``. ``excerpt`` is the
    sentence that triggered the warning. An empty list means none of the
    monitored patterns were found.
    """

    evidence_ids = {str(item.get("chunk_id", "")) for item in evidence}

    def has_prefix(prefix):
        return any(cid.startswith(prefix) for cid in evidence_ids)

    complaint_refuses = bool(_REFUSAL_IN_COMPLAINT.search(question))
    complaint_mentions_lab = bool(_LAB_TEST.search(question))
    warnings = []

    def add(code, message, sentence):
        warnings.append({"code": code, "message": message, "excerpt": sentence})

    for sentence in _sentences(answer):
        conditional = bool(_CONDITIONAL.search(sentence))

        m = _TIMELINE.search(sentence)
        if m and not _negated_before(sentence, m) and not has_prefix(
            E_COMMERCE_GRIEVANCE_ID_PREFIX
        ):
            add("TIMELINE_WITHOUT_SUPPORT",
                "A specific deadline is stated, but no Rule 4(5) evidence "
                "was selected to support it.", sentence)

        m = _PENALTY.search(sentence)
        if (m and not _negated_before(sentence, m)
                and has_prefix(SECTION_39_ID_PREFIX)):
            add("SECTION_39_CALLED_PENALTY",
                "Section 39 is described as a penalty. The supplied text "
                "describes remedies, not penalties.", sentence)

        m = _AUTO_LIABLE.search(sentence)
        if m and not _negated_before(sentence, m):
            add("AUTOMATIC_LIABILITY",
                "The answer says a party is automatically liable. Liability "
                "depends on the facts and the evidence.", sentence)

        m = _GUARANTEE.search(sentence)
        if m and not _negated_before(sentence, m):
            add("OUTCOME_GUARANTEE",
                "The answer uses guarantee-style wording about an outcome. "
                "Outcomes are not guaranteed.", sentence)

        m = _REFUSAL.search(sentence)
        if (m and not _negated_before(sentence, m) and not conditional
                and not complaint_refuses):
            add("REFUSAL_NOT_IN_COMPLAINT",
                "The answer states a refusal as fact, but the complaint does "
                "not describe one.", sentence)

        m = _ESTABLISHED_VIOLATION.search(sentence)
        if m and not _negated_before(sentence, m) and not conditional:
            add("VIOLATION_STATED_AS_FACT",
                "The answer states a breach or violation as established. "
                "Whether the facts establish it must be checked first.",
                sentence)

        m = _LAB_TEST.search(sentence)
        if (m and not _NEGATED_LAB.search(sentence)
                and not _negated_before(sentence, m)
                and not complaint_mentions_lab):
            add("LAB_TESTING_NOT_IN_FACTS",
                "The answer requires laboratory testing, which the complaint "
                "does not raise.", sentence)

    return warnings
