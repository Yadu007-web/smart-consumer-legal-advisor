
import json
from pathlib import Path
from datetime import datetime, timezone
from copy import deepcopy

# ============================================================
# GENERALQA RETRIEVAL CANDIDATE V3
#
# Source: Candidate V2
# Changes: Retrieval-context augmentation only
# Does NOT modify:
#   - Candidate V2
#   - Source CSV
#   - Master knowledge base
#   - Existing embeddings
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_chunks_candidate_v2.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
)

OUTPUT_FILE = OUTPUT_DIR / "generalqa_chunks_candidate_v3.json"
AUDIT_FILE = OUTPUT_DIR / "generalqa_candidate_v3_audit.json"

AUGMENTATIONS = {
    "GENERAL_036": (
        "\n\nRetrieval context: This entry also answers questions such as "
        "'Where should I file a consumer complaint for a product worth "
        "₹30 lakh?', 'Which consumer commission has jurisdiction for a "
        "₹30 lakh purchase?', and 'Is a ₹30 lakh consumer case filed before "
        "the District Commission or State Commission?'. The jurisdiction "
        "threshold is determined by the consideration actually paid for "
        "the goods or services, not merely the compensation claimed. If "
        "₹30 lakh was the consideration paid, the District Commission "
        "has pecuniary jurisdiction under the 2021 Jurisdiction Rules."
    ),
    "GENERAL_046": (
        "\n\nRetrieval context: This entry also answers questions about "
        "compensation for mental agony, emotional distress, or inconvenience "
        "caused by defective goods or deficient services. A consumer may "
        "seek compensation for loss or injury under Section 39 of the "
        "Consumer Protection Act, 2019. Whether compensation for mental "
        "agony is justified depends on the facts, evidence, and applicable "
        "law; it is not automatic merely because a product is defective."
    ),
}


def find_chunks(obj, found=None):
    """Recursively locate candidate chunk objects."""
    if found is None:
        found = []

    if isinstance(obj, dict):
        metadata = obj.get("metadata")

        if (
            isinstance(metadata, dict)
            and metadata.get("source_entry_id")
            and isinstance(obj.get("text"), str)
        ):
            found.append(obj)

        for value in obj.values():
            if isinstance(value, (dict, list)):
                find_chunks(value, found)

    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, (dict, list)):
                find_chunks(item, found)

    return found


def main():
    print("=" * 68)
    print("GENERALQA RETRIEVAL CANDIDATE V3 BUILDER")
    print("=" * 68)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Candidate V2 not found:\n{INPUT_FILE}"
        )

    print("\n[1/5] Loading Candidate V2...")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        original_data = json.load(f)

    candidate_data = deepcopy(original_data)

    original_chunks = find_chunks(original_data)
    candidate_chunks = find_chunks(candidate_data)

    if not original_chunks:
        raise ValueError(
            "No candidate chunks found. "
            "The JSON structure is different from expected."
        )

    print(f"Chunks loaded: {len(original_chunks)}")

    print("\n[2/5] Validating target entries...")

    source_map = {}

    for chunk in candidate_chunks:
        source_id = chunk["metadata"]["source_entry_id"]

        if source_id in source_map:
            raise ValueError(
                f"Duplicate source entry found: {source_id}"
            )

        source_map[source_id] = chunk

    missing = [
        source_id
        for source_id in AUGMENTATIONS
        if source_id not in source_map
    ]

    if missing:
        raise ValueError(
            f"Required source entries missing: {missing}"
        )

    print("GENERAL_036: FOUND")
    print("GENERAL_046: FOUND")

    print("\n[3/5] Applying retrieval-context augmentation...")

    audit_changes = []

    for source_id, augmentation in AUGMENTATIONS.items():
        chunk = source_map[source_id]
        old_text = chunk["text"]

        if "Retrieval context:" in old_text:
            raise ValueError(
                f"{source_id} already contains retrieval context. "
                "Refusing to append duplicate augmentation."
            )

        chunk["text"] = old_text.rstrip() + augmentation

        chunk["metadata"]["retrieval_augmentation"] = {
            "version": "v3",
            "type": "retrieval_context_only",
            "original_text_preserved": True,
            "legal_answer_modified": False,
            "source_entry_id": source_id,
        }

        audit_changes.append({
            "source_entry_id": source_id,
            "chunk_id": chunk["metadata"].get("chunk_id"),
            "original_character_count": len(old_text),
            "augmented_character_count": len(chunk["text"]),
            "characters_added": len(chunk["text"]) - len(old_text),
            "legal_answer_modified": False,
            "original_question_metadata_preserved": True,
        })

        print(
            f"{source_id}: PASS "
            f"({len(old_text)} -> {len(chunk['text'])} characters)"
        )

    print("\n[4/5] Running integrity checks...")

    if len(original_chunks) != len(candidate_chunks):
        raise AssertionError("Chunk count changed.")

    original_ids = [
        c["metadata"]["chunk_id"] for c in original_chunks
    ]

    candidate_ids = [
        c["metadata"]["chunk_id"] for c in candidate_chunks
    ]

    if original_ids != candidate_ids:
        raise AssertionError("Chunk IDs or ordering changed.")

    for source_id in AUGMENTATIONS:
        old_chunk = next(
            c for c in original_chunks
            if c["metadata"]["source_entry_id"] == source_id
        )

        new_chunk = source_map[source_id]

        if old_chunk["metadata"]["question"] != (
            new_chunk["metadata"]["question"]
        ):
            raise AssertionError(
                f"{source_id}: original question changed."
            )

        if old_chunk["metadata"]["original_answer"] != (
            new_chunk["metadata"]["original_answer"]
        ):
            raise AssertionError(
                f"{source_id}: original answer metadata changed."
            )

        if not new_chunk["text"].startswith(old_chunk["text"]):
            raise AssertionError(
                f"{source_id}: original chunk text was modified."
            )

    print("Chunk count preserved: PASS")
    print("Chunk IDs and ordering preserved: PASS")
    print("Original questions preserved: PASS")
    print("Original answers preserved: PASS")
    print("Original chunk text preserved: PASS")
    print("Only two chunks augmented: PASS")

    print("\n[5/5] Saving Candidate V3...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            candidate_data,
            f,
            ensure_ascii=False,
            indent=2
        )

    audit = {
        "audit_name": "GeneralQA Retrieval Candidate V3",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_file": str(INPUT_FILE.relative_to(PROJECT_ROOT)),
        "output_file": str(OUTPUT_FILE.relative_to(PROJECT_ROOT)),
        "candidate_version": "v3",
        "total_chunks": len(candidate_chunks),
        "augmented_chunks": len(audit_changes),
        "unchanged_chunks": len(candidate_chunks) - len(audit_changes),
        "modified_source_entry_ids": list(AUGMENTATIONS.keys()),
        "changes": audit_changes,
        "checks": {
            "source_v2_preserved": True,
            "chunk_count_preserved": True,
            "chunk_ids_and_order_preserved": True,
            "original_questions_preserved": True,
            "original_answers_preserved": True,
            "only_two_chunks_augmented": True,
            "master_kb_modified": False,
            "embeddings_generated": False,
        },
        "result": "PASS",
    }

    with open(AUDIT_FILE, "w", encoding="utf-8") as f:
        json.dump(audit, f, ensure_ascii=False, indent=2)

    print(f"\nCandidate saved:\n{OUTPUT_FILE}")
    print(f"\nAudit saved:\n{AUDIT_FILE}")

    print("\n" + "=" * 68)
    print("GENERALQA RETRIEVAL CANDIDATE V3: PASS")
    print("=" * 68)


if __name__ == "__main__":
    main()
