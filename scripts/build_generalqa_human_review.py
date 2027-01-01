import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "generalqa"
)

TESTSET_FILE = BASE_DIR / "generalqa_retrieval_testset_v3.json"
LABELS_FILE = BASE_DIR / "generalqa_retrieval_relevance_labels_v3.csv"
RANKINGS_FILE = BASE_DIR / "retrieval_v5" / "retrieval_rankings_v5.json"

OUTPUT_DIR = BASE_DIR / "human_review"
OUTPUT_FILE = OUTPUT_DIR / "generalqa_human_relevance_review_v1.csv"
AUDIT_FILE = OUTPUT_DIR / "generalqa_human_relevance_review_audit_v1.json"

TOP_K = 10

HUMAN_FIELDS = [
    "human_relevance_judgment",
    "human_reviewer_notes",
    "human_reviewer",
    "human_review_date",
    "human_review_status",
]

VALID_JUDGMENTS = {
    "RELEVANT",
    "PARTIALLY_RELEVANT",
    "NOT_RELEVANT",
    "MISSING_RELEVANT_SOURCE",
}


def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
        columns = reader.fieldnames

    if not columns:
        raise ValueError(f"No CSV columns found: {path}")

    return columns, rows


def validate_inputs(testset, label_rows, rankings):
    assert testset["version"] == "v3"
    assert testset["query_count"] == 20
    assert len(testset["queries"]) == 20
    assert len(label_rows) == 38
    assert len(rankings) == 20

    query_ids = {q["query_id"] for q in testset["queries"]}
    ranking_ids = {r["query_id"] for r in rankings}

    assert query_ids == ranking_ids, "Query IDs differ between testset and rankings."

    label_keys = [
        (row["query_id"], row["expected_source_id"])
        for row in label_rows
    ]

    assert len(label_keys) == len(set(label_keys)), (
        "Duplicate query/source assignments in original labels."
    )

    assert all(row["relevance_judgment"] in {
        "RELEVANT",
        "PARTIALLY_RELEVANT",
        "NOT_RELEVANT",
    } for row in label_rows), "Unexpected original relevance judgment."


def main():
    print("=" * 75)
    print("GENERALQA HUMAN RELEVANCE REVIEW BUILDER")
    print("=" * 75)

    testset = load_json(TESTSET_FILE)
    label_columns, label_rows = load_csv(LABELS_FILE)
    rankings = load_json(RANKINGS_FILE)

    validate_inputs(testset, label_rows, rankings)

    print("\n[1] Input validation: PASS")
    print(f"Queries: {len(testset['queries'])}")
    print(f"Existing assignments: {len(label_rows)}")
    print(f"Ranking records: {len(rankings)}")

    query_lookup = {
        q["query_id"]: q
        for q in testset["queries"]
    }

    ranking_lookup = {
        r["query_id"]: r
        for r in rankings
    }

    original_lookup = {
        (row["query_id"], row["expected_source_id"]): row
        for row in label_rows
    }

    review_rows = []
    existing_count = 0
    newly_added_count = 0

    # Add every top-10 result for each query.
    for query_id, query_data in query_lookup.items():

        ranked_results = ranking_lookup[query_id]["ranked_results"]

        for result in ranked_results[:TOP_K]:

            source_id = result["source_id"]
            key = (query_id, source_id)

            original = original_lookup.get(key)

            if original:
                row = dict(original)
                existing_count += 1

                row["review_row_type"] = "EXISTING_AI_ASSIGNMENT"
                row["original_ai_judgment"] = original["relevance_judgment"]
                row["original_ai_notes"] = original.get("reviewer_notes", "")
                row["original_judgment_provenance"] = (
                    original.get("judgment_provenance", "")
                )

            else:
                row = {
                    column: ""
                    for column in label_columns
                }

                row.update({
                    "query_id": query_id,
                    "query": query_data["query"],
                    "topic": query_data.get("topic", ""),
                    "expected_provisions": query_data.get(
                        "expected_provisions", ""
                    ),
                    "expected_source_id": source_id,
                    "source_question": "",
                    "source_answer": "",
                    "review_status": "NEW_TOP_RANKED_UNJUDGED_SOURCE",
                    "relevance_judgment": "",
                    "reviewer_notes": "",
                    "master_kb_required": "",
                    "missing_relevant_source_ids": "",
                    "evaluation_notes": query_data.get(
                        "evaluation_notes", ""
                    ),
                    "judgment_provenance": "NOT_YET_REVIEWED",
                    "dataset_version": "human_review_v1",
                })

                row["review_row_type"] = "NEW_TOP_RANKED_UNJUDGED_SOURCE"
                row["original_ai_judgment"] = ""
                row["original_ai_notes"] = ""
                row["original_judgment_provenance"] = ""

                newly_added_count += 1

            row["retrieval_rank_v5"] = result["rank"]
            row["retrieval_similarity_score_v5"] = result[
                "similarity_score"
            ]

            row["human_relevance_judgment"] = ""
            row["human_reviewer_notes"] = ""
            row["human_reviewer"] = ""
            row["human_review_date"] = ""
            row["human_review_status"] = "PENDING"

            row["allowed_human_judgments"] = (
                "RELEVANT | PARTIALLY_RELEVANT | NOT_RELEVANT"
            )

            review_rows.append(row)

    # Preserve original labels that did not appear in top 10.
    top_keys = {
        (row["query_id"], row["expected_source_id"])
        for row in review_rows
    }

    outside_top10_count = 0

    for original in label_rows:
        key = (
            original["query_id"],
            original["expected_source_id"],
        )

        if key in top_keys:
            continue

        row = dict(original)

        row["review_row_type"] = "EXISTING_AI_ASSIGNMENT_OUTSIDE_TOP10"
        row["original_ai_judgment"] = original["relevance_judgment"]
        row["original_ai_notes"] = original.get("reviewer_notes", "")
        row["original_judgment_provenance"] = (
            original.get("judgment_provenance", "")
        )

        row["retrieval_rank_v5"] = ""
        row["retrieval_similarity_score_v5"] = ""

        row["human_relevance_judgment"] = ""
        row["human_reviewer_notes"] = ""
        row["human_reviewer"] = ""
        row["human_review_date"] = ""
        row["human_review_status"] = "PENDING"

        row["allowed_human_judgments"] = (
            "RELEVANT | PARTIALLY_RELEVANT | NOT_RELEVANT"
        )

        review_rows.append(row)
        outside_top10_count += 1

    print("\n[2] Review rows constructed")
    print(f"Existing assignments inside top 10: {existing_count}")
    print(f"New unjudged top-10 results: {newly_added_count}")
    print(f"Existing assignments outside top 10: {outside_top10_count}")
    print(f"Total review rows: {len(review_rows)}")

    # Verify every original assignment is preserved.
    output_keys = {
        (row["query_id"], row["expected_source_id"])
        for row in review_rows
    }

    assert set(original_lookup.keys()).issubset(output_keys)

    # Verify all top-10 retrieval results are represented.
    expected_top_keys = set()

    for ranking in rankings:
        for result in ranking["ranked_results"][:TOP_K]:
            expected_top_keys.add((
                ranking["query_id"],
                result["source_id"],
            ))

    assert expected_top_keys.issubset(output_keys)

    # Verify no duplicate query/source combinations.
    output_key_list = [
        (row["query_id"], row["expected_source_id"])
        for row in review_rows
    ]

    assert len(output_key_list) == len(set(output_key_list))

    print("\n[3] Integrity checks: PASS")
    print("All 38 original assignments preserved.")
    print("All top-10 results represented.")
    print("No duplicate query/source pairs.")
    print("Original AI judgments preserved separately.")
    print("Human review fields initialized as PENDING.")

    # Preserve original columns and append review-specific columns.
    extra_columns = [
        "review_row_type",
        "original_ai_judgment",
        "original_ai_notes",
        "original_judgment_provenance",
        "retrieval_rank_v5",
        "retrieval_similarity_score_v5",
        *HUMAN_FIELDS,
        "allowed_human_judgments",
    ]

    output_columns = list(label_columns)

    for column in extra_columns:
        if column not in output_columns:
            output_columns.append(column)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=output_columns,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(review_rows)

    audit = {
        "dataset": "GeneralQA Human Relevance Review",
        "version": "v1",
        "source_testset_version": testset["version"],
        "source_label_provenance": testset["label_provenance"],
        "ranking_version": "v5",
        "top_k": TOP_K,
        "query_count": len(testset["queries"]),
        "original_assignment_count": len(label_rows),
        "existing_assignments_inside_top10": existing_count,
        "new_unjudged_top10_results": newly_added_count,
        "existing_assignments_outside_top10": outside_top10_count,
        "total_review_rows": len(review_rows),
        "human_review_status": "PENDING",
        "original_files_modified": False,
        "candidate_or_master_kb_modified": False,
        "integrity_checks": {
            "all_original_assignments_preserved": True,
            "all_top10_results_included": True,
            "no_duplicate_query_source_pairs": True,
            "original_ai_labels_preserved": True,
            "human_fields_separate": True,
        },
        "output_file": str(OUTPUT_FILE),
    }

    with AUDIT_FILE.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)

    print("\n[4] Output files")
    print(f"Review CSV: {OUTPUT_FILE}")
    print(f"Audit JSON: {AUDIT_FILE}")

    print("\n" + "=" * 75)
    print("GENERALQA HUMAN REVIEW BUILDER: PASS")
    print("=" * 75)


if __name__ == "__main__":
    main()