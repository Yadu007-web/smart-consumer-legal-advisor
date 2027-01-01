import json
import hashlib
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

EMBEDDINGS_FILE = (
    ROOT / "data/knowledge_base/embeddings/integrated_v1/"
    "embeddings.npy"
)

INDEX_FILE = (
    ROOT / "data/knowledge_base/embeddings/integrated_v1/"
    "embedding_index.json"
)

GENERATION_AUDIT_FILE = (
    ROOT / "data/knowledge_base/embeddings/integrated_v1/"
    "embedding_generation_audit.json"
)

OUTPUT_FILE = (
    ROOT / "data/knowledge_base/embeddings/integrated_v1/"
    "embedding_independent_audit.json"
)

EXPECTED_SHAPE = (431, 384)
EXPECTED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def main():

    print("=" * 75)
    print("INDEPENDENT EMBEDDING INTEGRITY AUDIT")
    print("=" * 75)

    for file in [
        DATASET_FILE,
        EMBEDDINGS_FILE,
        INDEX_FILE,
        GENERATION_AUDIT_FILE
    ]:
        if not file.exists():
            raise FileNotFoundError(file)

    print("\n[1] Loading files...")

    with open(DATASET_FILE, encoding="utf-8") as f:
        records = json.load(f)

    with open(INDEX_FILE, encoding="utf-8") as f:
        index = json.load(f)

    with open(GENERATION_AUDIT_FILE, encoding="utf-8") as f:
        generation_audit = json.load(f)

    embeddings = np.load(
        EMBEDDINGS_FILE,
        allow_pickle=False
    )

    eligible = [
        r for r in records
        if r.get("embedding_eligible") is True
    ]

    expected_ids = [
        r["chunk_id"] for r in eligible
    ]

    index_ids = [
        item.get("chunk_id") for item in index
    ]

    print("Source records:", len(records))
    print("Eligible records:", len(eligible))
    print("Index entries:", len(index))
    print("Embedding shape:", embeddings.shape)

    checks = {}

    def check(name, passed, details=""):
        checks[name] = bool(passed)
        print(
            f"{'PASS' if passed else 'FAIL'} | {name}"
            + (f" | {details}" if details else "")
        )

    print("\n[2] Matrix validation")

    finite = bool(np.isfinite(embeddings).all())

    correct_shape = embeddings.shape == EXPECTED_SHAPE

    norms = np.linalg.norm(embeddings, axis=1)

    normalized = bool(
        np.allclose(norms, 1.0, atol=1e-4)
    )

    check("Expected matrix shape", correct_shape)
    check("All values finite", finite)
    check("All vectors normalized", normalized)

    print("Minimum norm:", float(norms.min()))
    print("Maximum norm:", float(norms.max()))

    print("\n[3] Index validation")

    check(
        "Index row count matches matrix",
        len(index) == len(embeddings)
    )

    check(
        "Index IDs unique",
        len(index_ids) == len(set(index_ids))
    )

    check(
        "Index order matches eligible dataset",
        index_ids == expected_ids
    )

    check(
        "Row numbers sequential",
        [item.get("row") for item in index]
        == list(range(len(index)))
    )

    print("\n[4] Source-to-index traceability")

    source_map = {
        r["chunk_id"]: r
        for r in eligible
    }

    traceability_failures = []

    for item in index:

        cid = item.get("chunk_id")

        if cid not in source_map:
            traceability_failures.append({
                "chunk_id": cid,
                "issue": "Unknown source chunk"
            })
            continue

        source = source_map[cid]

        expected_hash = sha256_text(source["text"])

        if item.get("text_sha256") != expected_hash:
            traceability_failures.append({
                "chunk_id": cid,
                "issue": "Text hash mismatch"
            })

        if item.get("chunk_type") != source.get("chunk_type"):
            traceability_failures.append({
                "chunk_id": cid,
                "issue": "Chunk type mismatch"
            })

        if item.get("source_document") != source.get(
            "source_document"
        ):
            traceability_failures.append({
                "chunk_id": cid,
                "issue": "Source document mismatch"
            })

        if item.get("parent_chunk_id") != source.get(
            "parent_chunk_id"
        ):
            traceability_failures.append({
                "chunk_id": cid,
                "issue": "Parent ID mismatch"
            })

    check(
        "All index records trace to source",
        len(traceability_failures) == 0,
        f"Failures: {len(traceability_failures)}"
    )

    print("\n[5] Generation audit consistency")

    check(
        "Generation audit model correct",
        generation_audit.get("model") == EXPECTED_MODEL
    )

    check(
        "Generation audit dimension correct",
        generation_audit.get("embedding_dimension") == 384
    )

    check(
        "Generation audit chunk count correct",
        generation_audit.get("eligible_chunks") == len(eligible)
    )

    check(
        "Generation audit reports normalized",
        generation_audit.get("normalized_embeddings") is True
    )

    print("\n[6] Duplicate vector inspection")

    duplicate_vectors = []

    # Exact vector duplicates only.
    unique_rows = {}

    for row, vector in enumerate(embeddings):

        digest = hashlib.sha256(
            vector.tobytes()
        ).hexdigest()

        if digest in unique_rows:
            duplicate_vectors.append({
                "row": row,
                "duplicate_of_row": unique_rows[digest],
                "chunk_id": index[row]["chunk_id"]
            })
        else:
            unique_rows[digest] = row

    print("Exact duplicate vector pairs:", len(duplicate_vectors))

    checks["no_exact_duplicate_vectors"] = (
        len(duplicate_vectors) == 0
    )

    print(
        f"{'PASS' if checks['no_exact_duplicate_vectors'] else 'REVIEW'}"
        " | No exact duplicate vectors"
    )

    audit = {
        "model": EXPECTED_MODEL,
        "embedding_shape": list(embeddings.shape),
        "source_record_count": len(records),
        "eligible_count": len(eligible),
        "index_count": len(index),
        "traceability_failures": traceability_failures,
        "exact_duplicate_vectors": duplicate_vectors,
        "checks": checks,
        "passed": sum(checks.values()),
        "failed": sum(not value for value in checks.values()),
        "overall": (
            "PASS" if all(checks.values())
            else "REVIEW_REQUIRED"
        )
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 75)
    print("INDEPENDENT AUDIT SUMMARY")
    print("=" * 75)

    print("Passed:", audit["passed"])
    print("Failed:", audit["failed"])
    print("Overall:", audit["overall"])
    print("Audit:", OUTPUT_FILE)


if __name__ == "__main__":
    main()