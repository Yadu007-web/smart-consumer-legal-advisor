
import csv
import json
from pathlib import Path
from collections import Counter

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CSV_FILE = (
    PROJECT_ROOT
    / "data"
    / "research"
    / "GrahakNyay"
    / "data"
    / "GeneralQA"
    / "generalqa_final_reviewed.csv"
)

CHUNK_FILE = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_chunks_candidate_v2.json"
)

AUDIT_FILE = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_traceability_audit_v2.json"
)

EXPECTED_RECORDS = 56

EXPECTED_NEW_IDS = {
    "GENERAL_054",
    "GENERAL_055",
    "GENERAL_056",
}


def clean(value):
    if value is None:
        return ""
    return str(value).strip()


def fail(message):
    raise AssertionError(message)


def main():

    print("=" * 65)
    print("GENERALQA CHUNK TRACEABILITY AUDIT V2")
    print("=" * 65)

    # --------------------------------------------------
    # 1. Load source CSV
    # --------------------------------------------------

    print("\n[1/7] Loading source CSV...")

    if not CSV_FILE.exists():
        raise FileNotFoundError(CSV_FILE)

    with CSV_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        source_rows = list(csv.DictReader(f))

    if len(source_rows) != EXPECTED_RECORDS:
        fail(
            f"Expected {EXPECTED_RECORDS} source records, "
            f"found {len(source_rows)}."
        )

    source_map = {
        clean(row["source_entry_id"]): row
        for row in source_rows
    }

    if len(source_map) != len(source_rows):
        fail("Duplicate source IDs in CSV.")

    if not EXPECTED_NEW_IDS.issubset(source_map):
        fail("One or more new sector IDs are missing from CSV.")

    print(f"Source records: {len(source_rows)}")
    print("Unique source IDs: PASS")

    # --------------------------------------------------
    # 2. Load candidate JSON
    # --------------------------------------------------

    print("\n[2/7] Loading candidate chunks...")

    if not CHUNK_FILE.exists():
        raise FileNotFoundError(CHUNK_FILE)

    with CHUNK_FILE.open("r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = data["chunks"]

    if data.get("version") != "candidate_v2":
        fail("Candidate version metadata is not candidate_v2.")

    if data.get("record_count") != EXPECTED_RECORDS:
        fail("Candidate record_count metadata is incorrect.")

    print(f"Candidate chunks: {len(chunks)}")
    print("Candidate version: PASS")

    # --------------------------------------------------
    # 3. Check counts and unique IDs
    # --------------------------------------------------

    print("\n[3/7] Checking counts and identifiers...")

    if len(chunks) != len(source_rows):
        fail("Chunk count does not match source count.")

    chunk_ids = [chunk["id"] for chunk in chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        fail("Duplicate chunk IDs found.")

    source_ids = [
        chunk["metadata"]["source_entry_id"]
        for chunk in chunks
    ]

    if len(source_ids) != len(set(source_ids)):
        fail("Duplicate source mappings found.")

    if set(source_ids) != set(source_map.keys()):
        missing = set(source_map.keys()) - set(source_ids)
        extra = set(source_ids) - set(source_map.keys())

        fail(
            f"Source mapping mismatch. "
            f"Missing: {missing}; Extra: {extra}"
        )

    if not EXPECTED_NEW_IDS.issubset(set(source_ids)):
        fail("New sector entries missing from candidate chunks.")

    print("Chunk count: PASS")
    print("Unique chunk IDs: PASS")
    print("One-to-one source mapping: PASS")
    print("New sector entries: PASS")

    # --------------------------------------------------
    # 4. Compare source content
    # --------------------------------------------------

    print("\n[4/7] Comparing question and answer content...")

    content_errors = []

    for chunk in chunks:

        metadata = chunk["metadata"]
        source_id = metadata["source_entry_id"]
        source = source_map[source_id]

        expected_question = clean(source["Question"])
        expected_answer = clean(
            source["proposed_corrected_answer"]
        )

        expected_text = (
            f"Question: {expected_question}\n\n"
            f"Answer: {expected_answer}"
        )

        if chunk["text"] != expected_text:
            content_errors.append(
                f"{source_id}: chunk text mismatch"
            )

        if metadata["question"] != expected_question:
            content_errors.append(
                f"{source_id}: metadata question mismatch"
            )

        if metadata["original_answer"] != clean(
            source["Answer"]
        ):
            content_errors.append(
                f"{source_id}: original answer mismatch"
            )

    if content_errors:
        for error in content_errors:
            print("ERROR:", error)

        fail("Source content mismatch.")

    print("Question preservation: PASS")
    print("Proposed answer preservation: PASS")
    print("Original answer preservation: PASS")

    # --------------------------------------------------
    # 5. Verify metadata
    # --------------------------------------------------

    print("\n[5/7] Checking metadata traceability...")

    metadata_fields = {
        "source_dataset": "source_dataset",
        "source_file": "source_file",
        "source_filename": "Filename",
        "source_entry_number": "source_entry_number",
        "review_status": "review_status",
        "draft_version": "draft_version",
        "relevant_provisions_or_sources":
            "relevant_provisions_or_sources",
    }

    metadata_errors = []

    for chunk in chunks:

        metadata = chunk["metadata"]
        source_id = metadata["source_entry_id"]
        source = source_map[source_id]

        for chunk_field, csv_field in metadata_fields.items():

            if clean(metadata[chunk_field]) != clean(
                source[csv_field]
            ):
                metadata_errors.append(
                    f"{source_id}: {chunk_field} mismatch"
                )

        expected_urls = [
            url.strip()
            for url in clean(
                source["primary_source_urls"]
            ).split(";")
            if url.strip()
        ]

        if metadata["primary_source_urls"] != expected_urls:
            metadata_errors.append(
                f"{source_id}: source URL mismatch"
            )

        if metadata["source_type"] != "general_qa":
            metadata_errors.append(
                f"{source_id}: incorrect source_type"
            )

        if metadata["chunk_id"] != chunk["id"]:
            metadata_errors.append(
                f"{source_id}: chunk ID metadata mismatch"
            )

    if metadata_errors:
        for error in metadata_errors:
            print("ERROR:", error)

        fail("Metadata mismatch.")

    print("Source metadata: PASS")
    print("Legal references: PASS")
    print("Source URLs: PASS")
    print("Review statuses: PASS")
    print("Chunk metadata consistency: PASS")

    # --------------------------------------------------
    # 6. Check status distribution
    # --------------------------------------------------

    print("\n[6/7] Checking review status distribution...")

    source_statuses = Counter(
        clean(row["review_status"])
        for row in source_rows
    )

    chunk_statuses = Counter(
        chunk["metadata"]["review_status"]
        for chunk in chunks
    )

    if source_statuses != chunk_statuses:
        fail("Review status distribution changed.")

    print("Review status distribution: PASS")

    # --------------------------------------------------
    # 7. Save audit report
    # --------------------------------------------------

    print("\n[7/7] Saving traceability report...")

    audit = {
        "test": "GeneralQA Technical Test 2 - Candidate V2",
        "result": "PASS",
        "source_records": len(source_rows),
        "candidate_chunks": len(chunks),
        "unique_chunk_ids": len(set(chunk_ids)),
        "unique_source_ids": len(set(source_ids)),
        "new_sector_ids": sorted(EXPECTED_NEW_IDS),
        "checks": {
            "record_count_matches": True,
            "candidate_version_correct": True,
            "chunk_ids_unique": True,
            "source_mapping_unique": True,
            "all_source_records_mapped": True,
            "new_sector_entries_present": True,
            "question_text_preserved": True,
            "proposed_answer_preserved": True,
            "original_answer_preserved": True,
            "source_metadata_preserved": True,
            "legal_references_preserved": True,
            "source_urls_preserved": True,
            "review_statuses_preserved": True,
            "chunk_metadata_consistent": True,
        },
        "status_distribution": dict(chunk_statuses),
        "embedding_generation": "NOT_STARTED",
        "master_kb_integration": "NOT_STARTED",
    }

    with AUDIT_FILE.open("w", encoding="utf-8") as f:
        json.dump(
            audit,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)
    print("TECHNICAL TEST 2 - CANDIDATE V2: PASS")
    print("=" * 65)

    print(f"Source records  : {len(source_rows)}")
    print(f"Candidate chunks: {len(chunks)}")
    print(f"Unique mappings : {len(set(source_ids))}")

    print(f"\nAudit saved:\n{AUDIT_FILE}")

    print("\nEmbedding generation: NOT STARTED")
    print("Master KB integration: NOT STARTED")


if __name__ == "__main__":
    main()
