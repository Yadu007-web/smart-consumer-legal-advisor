"""Automatic legal-concept query expansion for the V8 retrieval pipeline.

The V8 evaluation script asks the operator for extra retrieval queries, but
the FastAPI service previously retrieved with the raw complaint alone. This
module derives a small number of legal-concept queries from the same expected
provision targets V8 already uses for evidence coverage, so live API
retrieval searches for the relevant statutes as well as the complaint's
everyday wording.

The original complaint always stays first and keeps the higher
``ORIGINAL_QUERY_WEIGHT`` configured in V8.
"""

MAX_EXPANSION_QUERIES = 3

CONCEPT_QUERIES = {
    "DEFECT": (
        "Consumer Protection Act 2019 definition of defect in goods "
        "Section 2(10)"
    ),
    "DEFICIENCY": (
        "Consumer Protection Act 2019 deficiency in service "
        "Section 2(11)"
    ),
    "WARRANTY": (
        "Consumer Protection Act 2019 warranty definition "
        "Section 2(20)"
    ),
    "UNFAIR_TRADE_PRACTICE": (
        "Consumer Protection Act 2019 unfair trade practice "
        "Section 2(47)"
    ),
    "ECOM_SELLER_RETURN_REFUND": (
        "Consumer Protection E-Commerce Rules 2020 Rule 6 seller "
        "return refund obligation"
    ),
    "ECOM_GRIEVANCE_REDRESSAL": (
        "Consumer Protection E-Commerce Rules 2020 Rule 4 "
        "grievance redressal mechanism"
    ),
    "REMEDIES": (
        "Consumer Protection Act 2019 Section 39 remedies refund "
        "replacement compensation"
    ),
}


def build_retrieval_queries(
    question: str,
    targets: list[tuple[str, str, str]] | None = None,
    max_expansions: int = MAX_EXPANSION_QUERIES,
) -> list[str]:
    """Return the original complaint followed by legal-concept queries.

    ``targets`` is the ``(concept, anchor, target_kind)`` list returned by
    ``v8.expected_provision_targets(question)``. Passing it in keeps this
    module free of the heavy retrieval/model imports.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("A non-empty consumer complaint is required.")

    queries = [question.strip()]
    if not targets or max_expansions <= 0:
        return queries

    seen = {queries[0].casefold()}
    for concept, _anchor, _target_kind in targets:
        expansion = CONCEPT_QUERIES.get(concept)
        if not expansion:
            continue
        key = expansion.casefold()
        if key in seen:
            continue
        seen.add(key)
        queries.append(expansion)
        if len(queries) - 1 >= max_expansions:
            break

    return queries
