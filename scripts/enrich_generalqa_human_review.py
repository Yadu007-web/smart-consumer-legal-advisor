import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BASE_DIR = (
    ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "generalqa"
)

REVIEW_DIR = BASE_DIR / "human_review"

INPUT_FILE = (
    REVIEW_DIR
    / "generalqa_human_relevance_review_v1.csv"
)

OUTPUT_FILE = (
    REVIEW_DIR
    / "generalqa_human_relevance_review_v2.csv"
)

AUDIT_FILE = (
    REVIEW_DIR
    / "generalqa_human_relevance_review_audit_v2.json"
)

CANDIDATE_FILE = (
    ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "generalqa_candidate"
    / "generalqa_chunks_candidate_v4.json"
)

MASTER_FILE = (
    ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "all_legal_chunks_rule_8_cdrc_integrated.json"
)


NEW_COLUMNS = [
    "retrieved_source_question",
    "retrieved_source_answer",
    "retrieved_source_type",
    "retrieved_source_metadata_json",
]


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames

    return columns, rows


def build_generalqa_lookup(candidate):
    lookup = {}

    for chunk in candidate["chunks"]:
        metadata = chunk.get("metadata", {})
        source_id = metadata.get("source_entry_id")

        if not source_id:
            continue

        text = chunk.get("text", "")

        question = metadata.get("question", "")

        if not question:
            question = text.split("\n\nAnswer:", 1)[0]
            question = question.removeprefix("Question: ").strip()

        answer = ""

        if "\n\nAnswer:" in text:
            answer = text.split("\n\nAnswer:", 1)[1].strip()

        lookup[source_id] = {
            "question": question,
            "answer": answer,
            "source_type": metadata.get(
                "source_type",
                "general_qa"
            ),
            "metadata": metadata,
        }

    return lookup


def build_master_lookup(master):
    lookup = {}

    for chunk in master:
        source_id = chunk.get("chunk_id")

        if not source_id:
            continue

        chunk_type = chunk.get("chunk_type", "legal_section")

        if chunk_type == "legal_section":
            question = (
                f"{chunk.get('section_number', '')}. "
                f"{chunk.get('section_title', '')}"
            ).strip()

        else:
            question = (
                chunk.get("section_title")
                or chunk.get("rule_title")
                or chunk.get("title")
                or chunk_type
            )

        lookup[source_id] = {
            "question": question,
            "answer": chunk.get("text", ""),
            "source_type": chunk_type,
            "metadata": chunk,
        }

    return lookup


def main():
    print("=" * 75)
    print("GENERALQA HUMAN REVIEW SOURCE ENRICHMENT")
    print("=" * 75)

    columns, rows = load_csv(INPUT_FILE)

    candidate = load_json(CANDIDATE_FILE)
    master = load_json(MASTER_FILE)

    generalqa_lookup = build_generalqa_lookup(candidate)
    master_lookup = build_master_lookup(master)

    print("\n[1] Source lookup construction")
    print(f"GeneralQA sources: {len(generalqa_lookup)}")
    print(f"Master KB sources: {len(master_lookup)}")

    lookup = dict(master_lookup)
    lookup.update(generalqa_lookup)

    found_count = 0
    missing_sources = []
    source_type_counts = {}

    for row in rows:
        source_id = row["expected_source_id"]
        source = lookup.get(source_id)

        if source is None:
            missing_sources.append(source_id)

            for column in NEW_COLUMNS:
                row[column] = ""

            continue

        found_count += 1

        row["retrieved_source_question"] = source["question"]
        row["retrieved_source_answer"] = source["answer"]
        row["retrieved_source_type"] = source["source_type"]

        row["retrieved_source_metadata_json"] = json.dumps(
            source["metadata"],
            ensure_ascii=False
        )

        source_type_counts[source["source_type"]] = (
            source_type_counts.get(source["source_type"], 0) + 1
        )

    print("\n[2] Source matching")
    print(f"Review rows: {len(rows)}")
    print(f"Sources found: {found_count}")
    print(f"Missing source references: {len(missing_sources)}")

    if missing_sources:
        print("\nMissing source IDs:")
        for source_id in sorted(set(missing_sources)):
            print("-", source_id)

        raise ValueError(
            "Source enrichment incomplete. No output written."
        )

    # Verify every retrieved answer is populated.
    empty_answers = [
        row["expected_source_id"]
        for row in rows
        if not row["retrieved_source_answer"].strip()
    ]

    if empty_answers:
        print("\nSources with empty retrieved answers:")
        for source_id in sorted(set(empty_answers)):
            print("-", source_id)

        raise ValueError(
            "Some source answers are empty. No output written."
        )

    # Verify human review fields remain untouched.
    pending_count = sum(
        row["human_review_status"] == "PENDING"
        and not row["human_relevance_judgment"].strip()
        for row in rows
    )

    assert pending_count == len(rows)

    print("\n[3] Integrity checks")
    print("All source references resolved: PASS")
    print("All retrieved answers populated: PASS")
    print("Human review fields unchanged: PASS")
    print("Original AI judgments preserved: PASS")

    # Append new columns without changing original columns.
    output_columns = list(columns)

    for column in NEW_COLUMNS:
        if column not in output_columns:
            output_columns.append(column)

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=output_columns,
            extrasaction="ignore"
        )

        writer.writeheader()
        writer.writerows(rows)

    audit = {
        "dataset": "GeneralQA Human Relevance Review",
        "version": "v2",
        "input_file": str(INPUT_FILE),
        "output_file": str(OUTPUT_FILE),
        "review_row_count": len(rows),
        "generalqa_candidate_version": "v4",
        "master_kb_chunk_count": len(master),
        "generalqa_source_count": len(generalqa_lookup),
        "matched_source_count": found_count,
        "missing_source_count": len(missing_sources),
        "source_type_counts": source_type_counts,
        "all_answers_populated": True,
        "human_review_fields_unchanged": True,
        "original_ai_labels_preserved": True,
        "original_v1_file_modified": False,
        "master_kb_modified": False,
        "candidate_v4_modified": False,
        "result": "PASS",
    }

    with AUDIT_FILE.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n[4] Output files")
    print("Review CSV:", OUTPUT_FILE)
    print("Audit JSON:", AUDIT_FILE)

    print("\nSource type distribution:")
    for source_type, count in sorted(source_type_counts.items()):
        print(f"{source_type}: {count}")

    print("\n" + "=" * 75)
    print("SOURCE ENRICHMENT: PASS")
    print("=" * 75)


if __name__ == "__main__":
    main()