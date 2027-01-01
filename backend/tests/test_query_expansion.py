from backend.app.services.query_expansion import (
    CONCEPT_QUERIES,
    MAX_EXPANSION_QUERIES,
    build_retrieval_queries,
)


def test_returns_original_complaint_when_no_targets():
    question = "My mixer stopped working during warranty."
    assert build_retrieval_queries(question, []) == [question]


def test_expands_from_expected_provision_targets():
    question = "My mixer stopped working during warranty."
    targets = [
        ("DEFECT", "CPA_2019_S002_D010", "defect"),
        ("WARRANTY", "CPA_2019_S002_D020", "warranty"),
    ]
    queries = build_retrieval_queries(question, targets)

    assert queries[0] == question
    assert queries[1] == CONCEPT_QUERIES["DEFECT"]
    assert queries[2] == CONCEPT_QUERIES["WARRANTY"]
    assert len(queries) == 3


def test_caps_expansion_count():
    targets = [(concept, "ANCHOR", "kind") for concept in CONCEPT_QUERIES]
    queries = build_retrieval_queries("Complaint", targets)

    assert len(queries) == MAX_EXPANSION_QUERIES + 1
    assert queries[0] == "Complaint"


def test_deduplicates_queries():
    targets = [
        ("DEFECT", "ANCHOR", "kind"),
        ("DEFECT", "ANCHOR", "kind"),
        ("REMEDIES", "ANCHOR", "kind"),
    ]
    queries = build_retrieval_queries("Complaint", targets)

    assert len(queries) == 3
    assert len(set(queries)) == 3


def test_unknown_concepts_are_ignored():
    targets = [("UNKNOWN_CONCEPT", "ANCHOR", "kind")]
    assert build_retrieval_queries("Complaint", targets) == ["Complaint"]


def test_blank_complaint_rejected():
    try:
        build_retrieval_queries("   ", [("DEFECT", "ANCHOR", "kind")])
    except ValueError:
        return
    raise AssertionError("Expected ValueError for an empty complaint")
