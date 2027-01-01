
import csv
import json
import hashlib
from pathlib import Path
from datetime import datetime

# ============================================================
# GENERALQA CHUNK CANDIDATE BUILDER V2
# Uses the restructured 56-record source dataset.
# Does NOT modify or integrate the master knowledge base.
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "research"
    / "GrahakNyay"
    / "data"
    / "GeneralQA"
    / "generalqa_final_reviewed.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
)

OUTPUT_FILE = OUTPUT_DIR / "generalqa_chunks_candidate_v2.json"
AUDIT_FILE = OUTPUT_DIR / "generalqa_chunking_audit_v2.json"

EXPECTED_RECORDS = 56

EXPECTED_NEW_IDS = {
    "GENERAL_054",
    "GENERAL_055",
    "GENERAL_056",
}

REQUIRED_COLUMNS = [
    "source_entry_id",
    "Question",
    "Answer",
    "proposed_corrected_answer",
    "Filename",
    "source_file",
    "source_entry_number",
    "review_status",
    "relevant_provisions_or_sources",
    "draft_version",
    "source_dataset",
    "primary_source_urls",
]


def fail(message):
    raise SystemExit(f"\nVALIDATION FAILED: {message}")


def clean(value):
    if value is None:
        return ""
    return str(value).strip()


def make_chunk_id(source_id):
    digest = hashlib.sha256(
        source_id.encode("utf-8")
    ).hexdigest()[:12]

    return f"GENERALQA_{digest}"


def main():

    print("=" * 65)
    print("GENERALQA CHUNK CANDIDATE BUILDER V2")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. Check input
    # --------------------------------------------------------

    if not INPUT_FILE.exists():
        fail(f"Input CSV not found:\n{INPUT_FILE}")

    if OUTPUT_FILE.exists():
        fail(
            f"Output already exists:\n{OUTPUT_FILE}\n"
            "Stopping to avoid overwriting an existing candidate."
        )

    print("\n[1/7] Reading source CSV...")

    with INPUT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        reader = csv.DictReader(f)

        if not reader.fieldnames:
            fail("CSV has no header.")

        missing_columns = [
            col for col in REQUIRED_COLUMNS
            if col not in reader.fieldnames
        ]

        if missing_columns:
            fail(f"Missing columns: {missing_columns}")

        rows = list(reader)

    print(f"Source records: {len(rows)}")

    if len(rows) != EXPECTED_RECORDS:
        fail(
            f"Expected {EXPECTED_RECORDS} records, "
            f"found {len(rows)}."
        )

    # --------------------------------------------------------
    # 2. Validate IDs and content
    # --------------------------------------------------------

    print("\n[2/7] Checking IDs and content...")

    ids = [
        clean(row["source_entry_id"])
        for row in rows
    ]

    if any(not value for value in ids):
        fail("Empty source_entry_id detected.")

    if len(ids) != len(set(ids)):
        fail("Duplicate source_entry_id detected.")

    missing_new_ids = EXPECTED_NEW_IDS - set(ids)

    if missing_new_ids:
        fail(f"Missing new source IDs: {missing_new_ids}")

    required_content = [
        "Question",
        "proposed_corrected_answer",
        "Answer",
        "review_status",
        "relevant_provisions_or_sources",
        "primary_source_urls",
    ]

    for index, row in enumerate(rows, start=1):

        for field in required_content:

            if not clean(row.get(field)):
                fail(
                    f"Record {index} "
                    f"({row['source_entry_id']}) "
                    f"has empty {field}."
                )

    print("Unique IDs: PASS")
    print("New sector IDs: PASS")
    print("Required content: PASS")

    # --------------------------------------------------------
    # 3. Validate duplicate questions
    # --------------------------------------------------------

    print("\n[3/7] Checking duplicate questions...")

    normalized_questions = [
        " ".join(
            clean(row["Question"]).lower().split()
        )
        for row in rows
    ]

    if len(normalized_questions) != len(
        set(normalized_questions)
    ):
        fail("Duplicate questions detected.")

    print("Duplicate questions: NONE")

    # --------------------------------------------------------
    # 4. Construct candidate chunks
    # --------------------------------------------------------

    print("\n[4/7] Constructing one chunk per QA pair...")

    chunks = []

    for row in rows:

        source_id = clean(row["source_entry_id"])
        question = clean(row["Question"])
        answer = clean(row["proposed_corrected_answer"])

        chunk_text = (
            f"Question: {question}\n\n"
            f"Answer: {answer}"
        )

        metadata = {
            "chunk_id": make_chunk_id(source_id),
            "source_entry_id": source_id,
            "source_type": "general_qa",
            "source_dataset": clean(row["source_dataset"]),
            "source_file": clean(row["source_file"]),
            "source_filename": clean(row["Filename"]),
            "source_entry_number": clean(
                row["source_entry_number"]
            ),
            "review_status": clean(row["review_status"]),
            "draft_version": clean(row["draft_version"]),
            "relevant_provisions_or_sources": clean(
                row["relevant_provisions_or_sources"]
            ),
            "primary_source_urls": [
                url.strip()
                for url in clean(
                    row["primary_source_urls"]
                ).split(";")
                if url.strip()
            ],
            "original_answer": clean(row["Answer"]),
            "question": question,
        }

        chunks.append({
            "id": metadata["chunk_id"],
            "text": chunk_text,
            "metadata": metadata,
        })

    # --------------------------------------------------------
    # 5. Validate chunk structure
    # --------------------------------------------------------

    print("\n[5/7] Validating chunk structure...")

    if len(chunks) != EXPECTED_RECORDS:
        fail("Chunk count does not match source record count.")

    chunk_ids = [
        chunk["id"]
        for chunk in chunks
    ]

    if len(chunk_ids) != len(set(chunk_ids)):
        fail("Duplicate generated chunk IDs.")

    for chunk in chunks:

        if not chunk["text"].startswith("Question: "):
            fail(f"Invalid text format: {chunk['id']}")

        if "\n\nAnswer: " not in chunk["text"]:
            fail(f"Answer missing: {chunk['id']}")

        metadata = chunk["metadata"]

        if not metadata["source_entry_id"]:
            fail(f"Missing source ID: {chunk['id']}")

        if not metadata["primary_source_urls"]:
            fail(f"Missing source URLs: {chunk['id']}")

        if not metadata["review_status"]:
            fail(f"Missing review status: {chunk['id']}")

    # Check the three new entries are represented correctly.

    chunk_source_ids = {
        chunk["metadata"]["source_entry_id"]
        for chunk in chunks
    }

    if not EXPECTED_NEW_IDS.issubset(chunk_source_ids):
        fail("New sector entries missing from generated chunks.")

    print("Chunk structure: PASS")
    print("Metadata completeness: PASS")
    print("New sector entries: PASS")

    # --------------------------------------------------------
    # 6. Check legal-review status distribution
    # --------------------------------------------------------

    print("\n[6/7] Reviewing status distribution...")

    status_counts = {}

    for chunk in chunks:

        status = chunk["metadata"]["review_status"]

        status_counts[status] = (
            status_counts.get(status, 0) + 1
        )

    for status, count in sorted(status_counts.items()):
        print(f"  {count:2d} | {status}")

    # --------------------------------------------------------
    # 7. Save candidate and audit
    # --------------------------------------------------------

    print("\n[7/7] Saving candidate files...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_data = {
        "dataset": "GeneralQA",
        "version": "candidate_v2",
        "created_at": datetime.now().astimezone().isoformat(),
        "source_file": str(INPUT_FILE),
        "record_count": len(chunks),
        "chunking_strategy": "one_question_answer_pair_per_chunk",
        "embedding_ready": False,
        "chunks": chunks,
    }

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:

        json.dump(
            output_data,
            f,
            ensure_ascii=False,
            indent=2
        )

    audit = {
        "test": "GeneralQA Technical Test 1 - Candidate V2",
        "created_at": datetime.now().astimezone().isoformat(),
        "source_records": len(rows),
        "generated_chunks": len(chunks),
        "unique_source_ids": len(set(ids)),
        "unique_chunk_ids": len(set(chunk_ids)),
        "new_sector_ids": sorted(EXPECTED_NEW_IDS),
        "duplicate_questions": 0,
        "empty_content": 0,
        "missing_metadata": 0,
        "status_distribution": status_counts,
        "checks": {
            "input_file_exists": True,
            "expected_record_count": True,
            "unique_source_ids": True,
            "new_sector_ids_present": True,
            "required_content": True,
            "unique_questions": True,
            "one_chunk_per_record": True,
            "unique_chunk_ids": True,
            "metadata_complete": True,
            "original_answers_preserved": True,
        },
        "result": "PASS",
        "embedding_ready": False,
        "notes": [
            "Candidate chunks only.",
            "No embeddings generated.",
            "No master KB modified.",
            "Original answers retained in metadata.",
            "Proposed corrected answers used as chunk text.",
            "Review statuses preserved without automatic approval.",
            "GENERAL_034 restructured as an overview.",
            "GENERAL_054, GENERAL_055 and GENERAL_056 added.",
            "Candidate v1 remains untouched.",
        ],
    }

    with AUDIT_FILE.open("w", encoding="utf-8") as f:

        json.dump(
            audit,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 65)
    print("TECHNICAL TEST 1 - CANDIDATE V2: PASS")
    print("=" * 65)

    print(f"Source records : {len(rows)}")
    print(f"Chunks created : {len(chunks)}")
    print(f"Unique IDs     : {len(set(chunk_ids))}")

    print(f"\nCandidate JSON:\n{OUTPUT_FILE}")
    print(f"\nAudit JSON:\n{AUDIT_FILE}")

    print("\nEmbedding generation: NOT STARTED")
    print("Master KB integration: NOT STARTED")


if __name__ == "__main__":
    main()
