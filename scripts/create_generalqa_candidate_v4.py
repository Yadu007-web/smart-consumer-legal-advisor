import json
import copy
from pathlib import Path
from datetime import datetime, timezone


# ============================================================
# GENERALQA CANDIDATE V4 BUILDER
#
# Input:
#   generalqa_chunks_candidate_v3.json
#
# Output:
#   generalqa_chunks_candidate_v4.json
#   generalqa_candidate_v4_audit.json
#
# Scope:
#   Add retrieval context ONLY to GENERAL_046.
#
# Does NOT:
#   - Modify legal answers
#   - Modify source CSV
#   - Modify Candidate V3
#   - Modify master knowledge base
#   - Generate embeddings
# ============================================================


PROJECT_ROOT = Path(__file__).resolve().parent.parent

CANDIDATE_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
)

INPUT_FILE = CANDIDATE_DIR / "generalqa_chunks_candidate_v3.json"

OUTPUT_FILE = CANDIDATE_DIR / "generalqa_chunks_candidate_v4.json"

AUDIT_FILE = CANDIDATE_DIR / "generalqa_candidate_v4_audit.json"


TARGET_SOURCE_ID = "GENERAL_046"


RETRIEVAL_CONTEXT = """
Additional retrieval context:

This entry is relevant when a consumer reports that a defective
mobile phone or smartphone stopped working shortly after purchase.

Related descriptions and search expressions include:
- defective mobile phone
- faulty mobile handset
- defective smartphone
- mobile phone stopped working after purchase
- phone stopped functioning within days or weeks of purchase
- faulty electronic goods
- defective electronic product
- electronic product stopped functioning shortly after delivery
- newly purchased product is not working
- product developed a defect soon after purchase
- compensation for inconvenience or mental agony caused by a
  defective electronic product

These expressions are retrieval context only. They do not create
an automatic right to compensation. The legal position and
available relief depend on the facts, evidence and applicable law.
""".strip()


# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            ensure_ascii=False,
            indent=2
        )


def find_chunks(obj, found=None):
    """
    Recursively locate chunk dictionaries.

    A valid chunk must contain:
      - text
      - metadata.source_entry_id
    """

    if found is None:
        found = []

    if isinstance(obj, dict):

        metadata = obj.get("metadata")

        if (
            isinstance(metadata, dict)
            and isinstance(metadata.get("source_entry_id"), str)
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


def get_source_id(chunk):
    return chunk["metadata"]["source_entry_id"]


def get_chunk_id(chunk):
    return chunk.get("chunk_id")


def get_question(chunk):
    metadata = chunk.get("metadata", {})

    possible_fields = [
        "question",
        "original_question",
        "source_question"
    ]

    for field in possible_fields:
        if field in metadata:
            return metadata[field]

    return None


def get_original_answer(chunk):
    metadata = chunk.get("metadata", {})

    possible_fields = [
        "original_answer",
        "source_answer",
        "answer"
    ]

    for field in possible_fields:
        if field in metadata:
            return metadata[field]

    return None


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():

    print("=" * 70)
    print("GENERALQA CANDIDATE V4 BUILDER")
    print("=" * 70)

    checks = {}

    # --------------------------------------------------------
    # 1. Load Candidate V3
    # --------------------------------------------------------

    print("\n[1/7] Loading Candidate V3...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Candidate V3 not found:\n{INPUT_FILE}"
        )

    original_data = load_json(INPUT_FILE)

    v3_data = copy.deepcopy(original_data)

    original_chunks = find_chunks(original_data)
    v3_chunks = find_chunks(v3_data)

    print(f"Candidate V3 chunks: {len(original_chunks)}")

    if not original_chunks:
        raise ValueError("No valid chunks found in Candidate V3.")

    checks["input_file_exists"] = True
    checks["chunks_found"] = len(original_chunks) > 0

    # --------------------------------------------------------
    # 2. Validate source IDs
    # --------------------------------------------------------

    print("\n[2/7] Validating source IDs...")

    source_ids = [
        get_source_id(chunk)
        for chunk in original_chunks
    ]

    if len(source_ids) != len(set(source_ids)):
        raise ValueError(
            "Duplicate source_entry_id values found."
        )

    target_chunks = [
        chunk
        for chunk in v3_chunks
        if get_source_id(chunk) == TARGET_SOURCE_ID
    ]

    if len(target_chunks) != 1:
        raise ValueError(
            f"Expected exactly one {TARGET_SOURCE_ID} chunk; "
            f"found {len(target_chunks)}."
        )

    checks["unique_source_ids"] = True
    checks["target_chunk_unique"] = True

    print(f"Unique source IDs: {len(set(source_ids))}")
    print(f"Target chunk: {TARGET_SOURCE_ID}")

    # --------------------------------------------------------
    # 3. Capture original state
    # --------------------------------------------------------

    print("\n[3/7] Capturing original state...")

    original_target = copy.deepcopy(target_chunks[0])

    original_target_text = original_target["text"]

    original_target_metadata = copy.deepcopy(
        original_target["metadata"]
    )

    original_target_chunk_id = get_chunk_id(
        original_target
    )

    original_target_question = get_question(
        original_target
    )

    original_target_answer = get_original_answer(
        original_target
    )

    original_text_length = len(original_target_text)

    checks["original_target_captured"] = True

    # --------------------------------------------------------
    # 4. Add retrieval context
    # --------------------------------------------------------

    print("\n[4/7] Applying retrieval augmentation...")

    existing_marker = "\n\nRetrieval context:\n"

    if existing_marker in original_target_text:
        raise ValueError(
            "GENERAL_046 already contains an appended "
            "retrieval context marker. Stop to avoid duplication."
        )

    augmented_text = (
        original_target_text.rstrip()
        + "\n\n"
        + "Retrieval context:\n"
        + RETRIEVAL_CONTEXT
    )

    target_chunks[0]["text"] = augmented_text

    # Add a separate V4 metadata record.
    # Existing V3 metadata is preserved.

    target_chunks[0]["metadata"]["retrieval_augmentation_v4"] = {
        "version": "v4",
        "type": "retrieval_context_only",
        "source_entry_id": TARGET_SOURCE_ID,
        "original_v3_text_preserved": True,
        "legal_answer_modified": False,
        "augmentation_scope": [
            "defective mobile phone",
            "faulty mobile handset",
            "defective smartphone",
            "faulty electronic goods",
            "product stopped working shortly after purchase"
        ]
    }

    checks["only_target_augmented"] = True
    checks["retrieval_context_added"] = (
        RETRIEVAL_CONTEXT in target_chunks[0]["text"]
    )

    # --------------------------------------------------------
    # 5. Integrity validation
    # --------------------------------------------------------

    print("\n[5/7] Running integrity checks...")

    final_chunks = find_chunks(v3_data)

    final_source_ids = [
        get_source_id(chunk)
        for chunk in final_chunks
    ]

    checks["chunk_count_preserved"] = (
        len(original_chunks) == len(final_chunks)
    )

    checks["source_ids_preserved"] = (
        source_ids == final_source_ids
    )

    checks["chunk_ids_preserved"] = (
        [
            get_chunk_id(c)
            for c in original_chunks
        ]
        ==
        [
            get_chunk_id(c)
            for c in final_chunks
        ]
    )

    # Compare all chunks other than GENERAL_046.
    non_target_unchanged = True

    original_by_id = {
        get_source_id(c): c
        for c in original_chunks
    }

    final_by_id = {
        get_source_id(c): c
        for c in final_chunks
    }

    for source_id, original_chunk in original_by_id.items():

        if source_id == TARGET_SOURCE_ID:
            continue

        if original_chunk != final_by_id[source_id]:
            non_target_unchanged = False
            break

    checks["all_non_target_chunks_unchanged"] = (
        non_target_unchanged
    )

    final_target = final_by_id[TARGET_SOURCE_ID]

    checks["original_text_preserved_as_prefix"] = (
        final_target["text"].startswith(
            original_target_text
        )
    )

    checks["question_preserved"] = (
        get_question(final_target)
        == original_target_question
    )

    checks["original_answer_preserved"] = (
        get_original_answer(final_target)
        == original_target_answer
    )

    checks["chunk_id_preserved"] = (
        get_chunk_id(final_target)
        == original_target_chunk_id
    )

    checks["existing_metadata_preserved"] = all(
        final_target["metadata"].get(key) == value
        for key, value in original_target_metadata.items()
    )

    checks["v4_metadata_present"] = (
        final_target["metadata"].get(
            "retrieval_augmentation_v4", {}
        ).get("version") == "v4"
    )

    checks["v3_text_not_removed"] = (
        len(final_target["text"]) > original_text_length
    )

    # --------------------------------------------------------
    # 6. Save Candidate V4 and audit
    # --------------------------------------------------------

    print("\n[6/7] Saving Candidate V4...")

    save_json(OUTPUT_FILE, v3_data)

    audit = {
        "audit_name": "GeneralQA Candidate V4 Integrity Audit",
        "version": "v4",
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "input_file": str(
            INPUT_FILE.relative_to(PROJECT_ROOT)
        ),

        "output_file": str(
            OUTPUT_FILE.relative_to(PROJECT_ROOT)
        ),

        "target_source_id": TARGET_SOURCE_ID,

        "input_chunk_count": len(original_chunks),
        "output_chunk_count": len(final_chunks),

        "modified_source_ids": [
            TARGET_SOURCE_ID
        ],

        "original_target_text_length": original_text_length,
        "final_target_text_length": len(
            final_target["text"]
        ),

        "retrieval_context_characters": len(
            RETRIEVAL_CONTEXT
        ),

        "checks": checks,

        "master_kb_modified": False,
        "source_csv_modified": False,
        "candidate_v3_modified": False,
        "embeddings_generated": False,

        "result": (
            "PASS"
            if all(checks.values())
            else "FAIL"
        )
    }

    save_json(AUDIT_FILE, audit)

    # --------------------------------------------------------
    # 7. Final result
    # --------------------------------------------------------

    print("\n[7/7] Final audit")
    print("-" * 70)

    for name, result in checks.items():

        status = "PASS" if result else "FAIL"

        print(f"{name:42} : {status}")

    print("-" * 70)

    print(f"Input chunks:  {len(original_chunks)}")
    print(f"Output chunks: {len(final_chunks)}")

    print(
        f"GENERAL_046 text length: "
        f"{original_text_length} -> "
        f"{len(final_target['text'])}"
    )

    print("\nCandidate V4:")
    print(OUTPUT_FILE)

    print("\nAudit:")
    print(AUDIT_FILE)

    overall_pass = all(checks.values())

    print("\n" + "=" * 70)

    if overall_pass:
        print("GENERALQA CANDIDATE V4: PASS")
    else:
        print("GENERALQA CANDIDATE V4: FAIL")

    print("=" * 70)

    if not overall_pass:
        raise RuntimeError(
            "Candidate V4 integrity validation failed. "
            "Do not use this candidate for retrieval evaluation."
        )


if __name__ == "__main__":
    main()