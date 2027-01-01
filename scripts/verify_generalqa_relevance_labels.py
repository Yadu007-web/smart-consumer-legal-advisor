
import json
import csv
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNK_FILE = (
    PROJECT_ROOT
    / "data/knowledge_base/chunks/generalqa_candidate"
    / "generalqa_chunks_candidate_v1.json"
)

TESTSET_FILE = (
    PROJECT_ROOT
    / "data/knowledge_base/evaluation/generalqa"
    / "generalqa_retrieval_testset_v1.json"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data/knowledge_base/evaluation/generalqa"
)

OUTPUT_CSV = OUTPUT_DIR / "generalqa_relevance_review_v1.csv"
OUTPUT_JSON = OUTPUT_DIR / "generalqa_relevance_review_v1.json"


def main():

    print("=" * 70)
    print("GENERALQA GOLD-LABEL RELEVANCE VERIFICATION")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Load candidate chunks
    # --------------------------------------------------

    print("\n[1/5] Loading candidate chunks...")

    if not CHUNK_FILE.exists():
        raise FileNotFoundError(CHUNK_FILE)

    with CHUNK_FILE.open("r", encoding="utf-8") as f:
        chunk_data = json.load(f)

    chunks = chunk_data["chunks"]

    chunk_map = {
        chunk["metadata"]["source_entry_id"]: chunk
        for chunk in chunks
    }

    print("Chunks loaded:", len(chunks))

    # --------------------------------------------------
    # 2. Load evaluation queries
    # --------------------------------------------------

    print("\n[2/5] Loading evaluation testset...")

    if not TESTSET_FILE.exists():
        raise FileNotFoundError(TESTSET_FILE)

    with TESTSET_FILE.open("r", encoding="utf-8") as f:
        testset = json.load(f)

    queries = testset["queries"]

    print("Queries loaded:", len(queries))

    # --------------------------------------------------
    # 3. Validate expected source IDs
    # --------------------------------------------------

    print("\n[3/5] Validating expected source IDs...")

    review_rows = []
    missing_ids = []

    for case in queries:

        for expected_id in case["expected_ids"]:

            if expected_id not in chunk_map:
                missing_ids.append({
                    "query_id": case["query_id"],
                    "source_id": expected_id
                })
                continue

            chunk = chunk_map[expected_id]
            metadata = chunk["metadata"]

            review_rows.append({
                "query_id": case["query_id"],
                "query": case["query"],
                "topic": case["topic"],
                "expected_provisions": case["expected_provisions"],
                "expected_source_id": expected_id,
                "source_question": metadata["question"],
                "source_answer": chunk["text"].split(
                    "\n\nAnswer: ", 1
                )[-1],
                "review_status": metadata["review_status"],
                "relevance_judgment": "",
                "reviewer_notes": "",
                "master_kb_required": case["master_kb_required"],
                "missing_relevant_source_ids": "",
                "evaluation_notes": case["notes"],
            })

    if missing_ids:
        print("Missing source mappings:")
        for item in missing_ids:
            print(item)

        raise ValueError("Some expected source IDs are missing.")

    print("Missing source IDs:", len(missing_ids))
    print("Expected source assignments:", len(review_rows))

    # --------------------------------------------------
    # 4. Generate review worksheet
    # --------------------------------------------------

    print("\n[4/5] Generating human-review worksheet...")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "query_id",
        "query",
        "topic",
        "expected_provisions",
        "expected_source_id",
        "source_question",
        "source_answer",
        "review_status",
        "relevance_judgment",
        "reviewer_notes",
        "master_kb_required",
        "missing_relevant_source_ids",
        "evaluation_notes",
    ]

    with OUTPUT_CSV.open(
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(review_rows)

    # JSON version for programmatic review.
    output_json = {
        "dataset": "GeneralQA Relevance Review",
        "version": "v1",
        "query_count": len(queries),
        "assignment_count": len(review_rows),
        "status": "AWAITING_HUMAN_REVIEW",
        "allowed_judgments": [
            "RELEVANT",
            "PARTIALLY_RELEVANT",
            "NOT_RELEVANT",
            "MISSING_RELEVANT_SOURCE"
        ],
        "queries": review_rows,
    }

    with OUTPUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(
            output_json,
            f,
            ensure_ascii=False,
            indent=2
        )

    # --------------------------------------------------
    # 5. Print review summary
    # --------------------------------------------------

    print("\n[5/5] Final validation...")

    assert len(review_rows) == sum(
        len(case["expected_ids"])
        for case in queries
    )

    print("Queries:", len(queries))
    print("Expected source assignments:", len(review_rows))
    print("Missing IDs:", len(missing_ids))
    print("CSV generated: PASS")
    print("JSON generated: PASS")

    print("\n" + "=" * 70)
    print("RELEVANCE REVIEW WORKSHEET CREATED")
    print("=" * 70)

    print("\nCSV:", OUTPUT_CSV)
    print("JSON:", OUTPUT_JSON)

    print("\nIMPORTANT:")
    print("Relevance labels have NOT been approved automatically.")
    print("Human review is required before retrieval evaluation.")
    print("No embeddings generated.")
    print("Master KB unchanged.")


if __name__ == "__main__":
    main()
