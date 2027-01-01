import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "generalqa"
    / "human_review"
    / "generalqa_human_relevance_review_v2.csv"
)

OUTPUT_FILE = (
    ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "generalqa"
    / "human_review"
    / "generalqa_human_review_batch_1.txt"
)

TARGET_QUERIES = [
    "GQ_TEST_002",
    "GQ_TEST_006",
    "GQ_TEST_007",
    "GQ_TEST_014",
]


def main():
    with INPUT_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    selected = [
        row for row in rows
        if row["query_id"] in TARGET_QUERIES
    ]

    output = []

    for query_id in TARGET_QUERIES:
        query_rows = [
            row for row in selected
            if row["query_id"] == query_id
        ]

        if not query_rows:
            raise ValueError(f"No rows found for {query_id}")

        query = query_rows[0]["query"]

        output.append("=" * 90)
        output.append(query_id)
        output.append("=" * 90)
        output.append(f"QUERY: {query}")
        output.append("")

        for row in sorted(
            query_rows,
            key=lambda r: (
                int(r["retrieval_rank_v5"])
                if r["retrieval_rank_v5"].strip()
                else 999
            )
        ):
            output.append("-" * 90)
            output.append(
                f"SOURCE: {row['expected_source_id']}"
            )
            output.append(
                f"V5 RANK: {row['retrieval_rank_v5'] or 'Outside top 10'}"
            )
            output.append(
                f"SIMILARITY: {row['retrieval_similarity_score_v5']}"
            )
            output.append(
                f"ROW TYPE: {row['review_row_type']}"
            )
            output.append(
                f"ORIGINAL AI JUDGMENT: "
                f"{row['original_ai_judgment'] or 'UNJUDGED'}"
            )
            output.append(
                f"ORIGINAL AI NOTES: {row['original_ai_notes']}"
            )
            output.append("")
            output.append("SOURCE QUESTION:")
            output.append(row["retrieved_source_question"])
            output.append("")
            output.append("SOURCE ANSWER:")
            output.append(row["retrieved_source_answer"])
            output.append("")

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    OUTPUT_FILE.write_text(
        "\n".join(output),
        encoding="utf-8"
    )

    print("=" * 75)
    print("GENERALQA HUMAN REVIEW — BATCH 1")
    print("=" * 75)
    print(f"Queries: {len(TARGET_QUERIES)}")
    print(f"Review rows: {len(selected)}")
    print(f"Output: {OUTPUT_FILE}")
    print("\nBATCH PREPARATION: PASS")


if __name__ == "__main__":
    main()