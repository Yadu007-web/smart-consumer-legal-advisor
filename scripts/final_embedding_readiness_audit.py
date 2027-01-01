import json
import hashlib
from pathlib import Path
from collections import Counter
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

AUDIT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "final_embedding_readiness_audit.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
TARGET_LIMIT = 220
EXPECTED_ELIGIBLE = 431


def main():

    print("=" * 75)
    print("FINAL EMBEDDING READINESS AUDIT")
    print("=" * 75)

    with open(INPUT_FILE, encoding="utf-8") as f:
        records = json.load(f)

    print("\n[1] Loading embedding model configuration...")

    model = SentenceTransformer(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model_limit = model.max_seq_length
    transformer_limit = (
        model[0].auto_model.config.max_position_embeddings
    )

    print("Model:", MODEL_NAME)
    print("SentenceTransformer limit:", model_limit)
    print("Transformer position limit:", transformer_limit)
    print("Target chunk limit:", TARGET_LIMIT)

    print("\n[2] Identifying eligible records...")

    eligible = [
        r for r in records
        if r.get("embedding_eligible") is True
    ]

    ineligible = [
        r for r in records
        if r.get("embedding_eligible") is False
    ]

    print("Total records:", len(records))
    print("Eligible:", len(eligible))
    print("Ineligible:", len(ineligible))

    print("\n[3] Validating record content...")

    failures = {
        "empty_text": [],
        "missing_ids": [],
        "duplicate_ids": [],
        "oversized_chunks": [],
        "token_count_mismatches": [],
        "invalid_types": [],
        "duplicate_texts": []
    }

    ids = [r.get("chunk_id") for r in records]

    if None in ids:
        failures["missing_ids"].append("Missing chunk_id")

    counts = Counter(ids)

    failures["duplicate_ids"] = [
        cid for cid, count in counts.items()
        if count > 1
    ]

    text_hashes = {}

    token_counts = []
    type_counts = Counter()

    for chunk in eligible:

        cid = chunk.get("chunk_id")
        text = chunk.get("text")

        if not isinstance(text, str) or not text.strip():
            failures["empty_text"].append(cid)
            continue

        chunk_type = chunk.get("chunk_type")

        if not chunk_type:
            failures["invalid_types"].append(cid)

        type_counts[chunk_type] += 1

        tokens = tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )["input_ids"]

        token_count = len(tokens)
        token_counts.append(token_count)

        if token_count > TARGET_LIMIT:
            failures["oversized_chunks"].append({
                "chunk_id": cid,
                "tokens": token_count
            })

        if chunk.get("token_count") != token_count:
            failures["token_count_mismatches"].append({
                "chunk_id": cid,
                "stored": chunk.get("token_count"),
                "actual": token_count
            })

        digest = hashlib.sha256(
            text.encode("utf-8")
        ).hexdigest()

        text_hashes.setdefault(digest, []).append(cid)

    failures["duplicate_texts"] = [
        group for group in text_hashes.values()
        if len(group) > 1
    ]

    print("Empty text:", len(failures["empty_text"]))
    print("Missing IDs:", len(failures["missing_ids"]))
    print("Duplicate IDs:", len(failures["duplicate_ids"]))
    print("Oversized chunks:", len(failures["oversized_chunks"]))
    print("Token count mismatches:", len(failures["token_count_mismatches"]))
    print("Missing chunk types:", len(failures["invalid_types"]))
    print("Exact duplicate text groups:", len(failures["duplicate_texts"]))

    print("\n[4] Chunk type distribution")

    for chunk_type, count in sorted(type_counts.items()):
        print(f"{chunk_type}: {count}")

    print("\n[5] Token distribution")

    if token_counts:
        token_counts_sorted = sorted(token_counts)

        print("Minimum:", min(token_counts_sorted))
        print("Maximum:", max(token_counts_sorted))
        print("Average:", round(sum(token_counts) / len(token_counts), 2))
        print("Median:", token_counts_sorted[len(token_counts_sorted) // 2])

    print("\n[6] Final validation")

    checks = {
        "expected_model": model.get_sentence_embedding_dimension() == 384,
        "sentence_transformer_limit_is_256": model_limit == 256,
        "transformer_limit_is_512": transformer_limit == 512,
        "target_limit_is_220": TARGET_LIMIT == 220,
        "expected_eligible_count": len(eligible) == EXPECTED_ELIGIBLE,
        "all_records_have_ids": None not in ids,
        "all_ids_unique": not failures["duplicate_ids"],
        "no_empty_eligible_text": not failures["empty_text"],
        "all_chunks_within_limit": not failures["oversized_chunks"],
        "token_counts_match": not failures["token_count_mismatches"],
        "all_eligible_records_have_types": not failures["invalid_types"]
    }

    for name, passed in checks.items():
        print(f"{'PASS' if passed else 'FAIL'} | {name}")

    # Exact duplicate text is reported for investigation,
    # but does not automatically fail: different legal provisions
    # may legitimately contain identical wording.

    audit = {
        "model": MODEL_NAME,
        "embedding_dimension": model.get_sentence_embedding_dimension(),
        "sentence_transformer_limit": model_limit,
        "transformer_position_limit": transformer_limit,
        "target_token_limit": TARGET_LIMIT,
        "total_records": len(records),
        "eligible_records": len(eligible),
        "ineligible_records": len(ineligible),
        "token_statistics": {
            "minimum": min(token_counts) if token_counts else None,
            "maximum": max(token_counts) if token_counts else None,
            "average": round(sum(token_counts) / len(token_counts), 2)
                if token_counts else None
        },
        "chunk_type_distribution": dict(type_counts),
        "failures": failures,
        "checks": checks,
        "overall": "PASS" if all(checks.values()) else "REVIEW_REQUIRED",
        "embeddings_generated": False
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 75)
    print("FINAL RESULT")
    print("=" * 75)

    print("Passed:", sum(checks.values()))
    print("Failed:", sum(not value for value in checks.values()))
    print("Exact duplicate text groups:", len(failures["duplicate_texts"]))
    print("Overall:", audit["overall"])
    print("Embeddings generated: NO")
    print("Audit:", AUDIT_FILE)


if __name__ == "__main__":
    main()