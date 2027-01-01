import json
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

RETRIEVAL_FILE = (
    ROOT / "data/knowledge_base/evaluation/faiss_v1/"
    / "faiss_retrieval_results_v1.json"
)

KB_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

OUTPUT_DIR = (
    ROOT / "data/knowledge_base/evaluation/faiss_v1"
)

OUTPUT_FILE = OUTPUT_DIR / "faiss_human_review_v1.csv"


def main():

    retrieval = json.loads(
        RETRIEVAL_FILE.read_text(encoding="utf-8")
    )

    dataset = json.loads(
        KB_FILE.read_text(encoding="utf-8")
    )

    if isinstance(dataset, dict):
        chunks = dataset.get("chunks", [])
    else:
        chunks = dataset

    lookup = {
        c["chunk_id"]: c
        for c in chunks
        if c.get("chunk_id")
    }

    rows = []

    for query_record in retrieval:

        query_id = query_record["query_id"]
        query = query_record["query"]

        for result in query_record.get("top_k", []):

            chunk_id = result["chunk_id"]
            chunk = lookup.get(chunk_id, {})

            text = (
                chunk.get("text")
                or chunk.get("chunk_text")
                or chunk.get("content")
                or chunk.get("answer")
                or ""
            )

            rows.append({
                "query_id": query_id,
                "query": query,
                "rank": result.get("rank"),
                "chunk_id": chunk_id,
                "similarity_score": result.get(
                    "similarity_score"
                ),
                "chunk_type": result.get("chunk_type"),
                "source_document": result.get(
                    "source_document"
                ),
                "parent_chunk_id": result.get(
                    "parent_chunk_id"
                ),
                "retrieved_text": text,
                "human_relevance_label": "",
                "review_notes": ""
            })

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = list(rows[0].keys())

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8-sig",
        newline=""
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print("=" * 70)
    print("FAISS HUMAN REVIEW WORKSHEET")
    print("=" * 70)

    print("Queries:", len(retrieval))
    print("Retrieved chunks:", len(rows))
    print("Output:", OUTPUT_FILE)

    print("\nRelevance labels:")
    print("3 = Directly relevant")
    print("2 = Relevant supporting information")
    print("1 = Related but not useful enough")
    print("0 = Irrelevant")

    print("\nLeave no relevance label blank when reviewing.")

    print("\nWORKSHEET CREATED SUCCESSFULLY")


if __name__ == "__main__":
    main()