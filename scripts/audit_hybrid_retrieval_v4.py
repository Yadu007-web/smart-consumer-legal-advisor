import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

KB_PATH = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

V3_PATH = (
    ROOT / "data/knowledge_base/evaluation/hybrid_v3/"
    "hybrid_retrieval_results_v3.json"
)

V4_PATH = (
    ROOT / "data/knowledge_base/evaluation/hybrid_v4/"
    "hybrid_retrieval_results_v4.json"
)

OUTPUT_PATH = (
    ROOT / "data/knowledge_base/evaluation/hybrid_v4/"
    "hybrid_v4_independent_audit.json"
)

MAX_CANDIDATES = 30
FINAL_TOP_K = 10

results = []


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def add_check(name, passed, details=""):
    results.append({
        "check": name,
        "status": "PASS" if passed else "FAIL",
        "details": details
    })


def is_retrieval_only(text):
    text = text.lower()

    markers = [
        "these expressions are retrieval context only",
        "expressions are retrieval context only"
    ]

    return any(marker in text for marker in markers)


print("=" * 70)
print("HYBRID RETRIEVAL V4 - INDEPENDENT AUDIT")
print("=" * 70)


# ------------------------------------------------------------
# LOAD FILES
# ------------------------------------------------------------

kb = load_json(KB_PATH)
v3 = load_json(V3_PATH)
v4 = load_json(V4_PATH)

kb_lookup = {
    x["chunk_id"]: x
    for x in kb
    if x.get("embedding_eligible") is True
}

v3_queries = {
    x["query_id"]: x
    for x in v3["queries"]
}

v4_queries = {
    x["query_id"]: x
    for x in v4["queries"]
}

print("\nKB eligible records:", len(kb_lookup))
print("V3 queries:", len(v3_queries))
print("V4 queries:", len(v4_queries))


# ------------------------------------------------------------
# GLOBAL CHECKS
# ------------------------------------------------------------

add_check(
    "All six queries processed",
    len(v4_queries) == 6 and set(v3_queries) == set(v4_queries),
    f"V3={len(v3_queries)}, V4={len(v4_queries)}"
)

add_check(
    "Correct reranker model",
    v4.get("cross_encoder_model")
    == "cross-encoder/ms-marco-MiniLM-L-6-v2",
    str(v4.get("cross_encoder_model"))
)

add_check(
    "CPU execution recorded",
    v4.get("cross_encoder_device") == "cpu",
    str(v4.get("cross_encoder_device"))
)

add_check(
    "Original KB declared unchanged",
    v4.get("original_knowledge_base_modified") is False
)

add_check(
    "Original FAISS index declared unchanged",
    v4.get("original_faiss_index_modified") is False
)


# ------------------------------------------------------------
# QUERY-LEVEL CHECKS
# ------------------------------------------------------------

total_candidates = 0
total_excluded = 0
total_final = 0

all_query_checks_pass = True

for query_id, q4 in v4_queries.items():

    q3 = v3_queries.get(query_id)

    if q3 is None:
        all_query_checks_pass = False
        continue

    print("\n" + "-" * 65)
    print("AUDITING:", query_id)

    fused = q3["fused_results"][:MAX_CANDIDATES]

    reranked = q4["all_reranked_candidates"]
    final = q4["final_reranked_results"]
    excluded = q4["excluded_candidates"]

    total_candidates += len(reranked)
    total_excluded += len(excluded)
    total_final += len(final)

    # Expected candidates after retrieval-only exclusion.
    expected_ids = []

    for candidate in fused:

        record = kb_lookup.get(candidate["chunk_id"])

        if record is None:
            continue

        text = record.get("text", "").strip()

        if not text or is_retrieval_only(text):
            continue

        expected_ids.append(candidate["chunk_id"])

    actual_ids = [
        x["chunk_id"] for x in reranked
    ]

    # 1. Candidate count
    count_ok = (
        q4["candidate_count"] == len(fused)
        and q4["reranked_candidate_count"] == len(reranked)
    )

    print("Selected candidates:", len(fused))
    print("Reranked candidates:", len(reranked))
    print("Excluded candidates:", len(excluded))

    # 2. Candidate preservation
    preservation_ok = (
        set(actual_ids) == set(expected_ids)
        and len(actual_ids) == len(expected_ids)
    )

    # 3. No duplicate IDs
    unique_ok = len(actual_ids) == len(set(actual_ids))

    # 4. Every ID exists in KB
    ids_exist_ok = all(
        chunk_id in kb_lookup
        for chunk_id in actual_ids
    )

    # 5. No retrieval-only chunks
    no_retrieval_only = all(
        not is_retrieval_only(x.get("text", ""))
        for x in reranked
    )

    # 6. Text preserved
    text_ok = all(
        x.get("text") == kb_lookup[x["chunk_id"]].get("text")
        for x in reranked
    )

    # 7. Original RRF metadata preserved
    rrf_ok = True

    v3_lookup = {
        x["chunk_id"]: x
        for x in fused
    }

    for record in reranked:

        original = v3_lookup.get(record["chunk_id"])

        if original is None:
            rrf_ok = False
            break

        for field in [
            "rrf_score",
            "faiss_rank",
            "faiss_score",
            "bm25_rank",
            "bm25_score",
            "best_rank",
            "fusion_rank"
        ]:

            if record.get(field) != original.get(field):
                rrf_ok = False
                break

        if not rrf_ok:
            break

    # 8. Cross-encoder scores exist and are finite
    scores_ok = all(
        isinstance(x.get("cross_encoder_score"), (int, float))
        and math.isfinite(x["cross_encoder_score"])
        for x in reranked
    )

    # 9. Scores sorted descending
    sorting_ok = all(
        reranked[i]["cross_encoder_score"]
        >= reranked[i + 1]["cross_encoder_score"]
        for i in range(len(reranked) - 1)
    )

    # 10. Rerank positions correct
    ranks_ok = all(
        x.get("rerank_rank") == i
        for i, x in enumerate(reranked, start=1)
    )

    # 11. Final top 10 matches full ranking
    final_ok = (
        final == reranked[:FINAL_TOP_K]
        and len(final) == min(FINAL_TOP_K, len(reranked))
    )

    checks = {
        "Candidate counts consistent": count_ok,
        "All expected candidates preserved": preservation_ok,
        "No duplicate candidate IDs": unique_ok,
        "All candidate IDs exist in KB": ids_exist_ok,
        "Retrieval-only chunks excluded": no_retrieval_only,
        "Original text preserved": text_ok,
        "FAISS/BM25/RRF metadata preserved": rrf_ok,
        "Cross-encoder scores valid": scores_ok,
        "Scores sorted descending": sorting_ok,
        "Rerank positions correct": ranks_ok,
        "Final top 10 correct": final_ok
    }

    for name, passed in checks.items():

        print(
            "[{}] {}".format(
                "PASS" if passed else "FAIL",
                name
            )
        )

        if not passed:
            all_query_checks_pass = False

    # Verify source metadata
    metadata_ok = all(
        x.get("source_document")
        == kb_lookup[x["chunk_id"]].get("source_document")
        and x.get("chunk_type")
        == kb_lookup[x["chunk_id"]].get("chunk_type")
        for x in reranked
    )

    print(
        "[{}] Source metadata preserved".format(
            "PASS" if metadata_ok else "FAIL"
        )
    )

    if not metadata_ok:
        all_query_checks_pass = False


add_check(
    "All query-level integrity checks",
    all_query_checks_pass
)


# ------------------------------------------------------------
# SUMMARY
# ------------------------------------------------------------

passed = sum(
    x["status"] == "PASS"
    for x in results
)

failed = sum(
    x["status"] == "FAIL"
    for x in results
)

audit = {
    "audit_version": "hybrid_v4_independent_audit_v1",
    "total_checks": len(results),
    "passed": passed,
    "failed": failed,
    "total_reranked_candidates": total_candidates,
    "total_excluded_candidates": total_excluded,
    "total_final_results": total_final,
    "status": "PASS" if failed == 0 else "REVIEW_REQUIRED",
    "checks": results
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=2, ensure_ascii=False)


print("\n" + "=" * 70)
print("AUDIT SUMMARY")
print("=" * 70)

print("Total checks:", len(results))
print("Passed:", passed)
print("Failed:", failed)
print("Reranked candidates:", total_candidates)
print("Excluded candidates:", total_excluded)
print("Final results:", total_final)

print("\nSTATUS:", audit["status"])
print("Saved:", OUTPUT_PATH)
