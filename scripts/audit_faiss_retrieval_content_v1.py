
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RETRIEVAL_FILE = (
    PROJECT_ROOT
    / "data/knowledge_base/evaluation/faiss_v1/"
    / "faiss_retrieval_results_v1.json"
)

DATASET_FILE = (
    PROJECT_ROOT
    / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

TOP_K = 5


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_chunk_text(chunk):
    """Find the actual text field without assuming one schema."""

    possible_fields = [
        "text",
        "chunk_text",
        "content",
        "section_text",
        "answer",
        "page_content",
    ]

    for field in possible_fields:
        value = chunk.get(field)

        if isinstance(value, str) and value.strip():
            return value

    return None


def main():

    print("=" * 80)
    print("FAISS RETRIEVAL CONTENT AUDIT V1")
    print("=" * 80)

    # --------------------------------------------------
    # 1. Load files
    # --------------------------------------------------

    print("\n[1] Loading retrieval results...")
    retrieval_data = load_json(RETRIEVAL_FILE)

    print("[2] Loading embedding dataset...")
    dataset = load_json(DATASET_FILE)

    if not isinstance(retrieval_data, list):
        raise TypeError("Retrieval results must be a list.")

    if isinstance(dataset, dict):
        chunks = dataset.get("chunks", [])
    else:
        chunks = dataset

    if not isinstance(chunks, list):
        raise TypeError("Embedding dataset chunks must be a list.")

    # --------------------------------------------------
    # 2. Build chunk lookup
    # --------------------------------------------------

    chunk_lookup = {}

    for chunk in chunks:

        chunk_id = chunk.get("chunk_id")

        if chunk_id:
            chunk_lookup[chunk_id] = chunk

    print("\nKnowledge-base records:", len(chunk_lookup))
    print("Queries found:", len(retrieval_data))

    # --------------------------------------------------
    # 3. Audit each query
    # --------------------------------------------------

    missing_chunks = []
    missing_text = []

    for query_number, query_record in enumerate(
        retrieval_data, start=1
    ):

        print("\n" + "=" * 80)
        print(f"QUERY {query_number}")
        print("=" * 80)

        print("Query ID:", query_record.get("query_id"))
        print("Query:", query_record.get("query"))

        results = query_record.get("top_k", [])

        for result in results[:TOP_K]:

            rank = result.get("rank")
            chunk_id = result.get("chunk_id")

            print("\n" + "-" * 80)
            print("RANK:", rank)
            print("CHUNK ID:", chunk_id)
            print(
                "SIMILARITY:",
                result.get("similarity_score")
            )

            chunk = chunk_lookup.get(chunk_id)

            if chunk is None:

                print("WARNING: Chunk not found in dataset.")

                missing_chunks.append({
                    "query_id": query_record.get("query_id"),
                    "chunk_id": chunk_id
                })

                continue

            print("TYPE:", chunk.get("chunk_type"))
            print("SOURCE:", chunk.get("source_document"))

            print(
                "PARENT:",
                chunk.get("parent_id")
                or chunk.get("parent_chunk_id")
            )

            text = get_chunk_text(chunk)

            print("\nCHUNK TEXT:\n")

            if text:
                print(text)
            else:
                print("WARNING: Text field not found.")

                print(
                    "Available fields:",
                    list(chunk.keys())
                )

                missing_text.append(chunk_id)

    # --------------------------------------------------
    # 4. Audit summary
    # --------------------------------------------------

    print("\n" + "=" * 80)
    print("CONTENT AUDIT SUMMARY")
    print("=" * 80)

    print("Total queries:", len(retrieval_data))
    print("Total retrieved records inspected:",
          sum(
              len(q.get("top_k", [])[:TOP_K])
              for q in retrieval_data
          ))

    print("Missing chunks:", len(missing_chunks))
    print("Missing text:", len(missing_text))

    if missing_chunks:
        print("\nMissing chunk IDs:")

        for item in missing_chunks:
            print(item)

    if missing_text:
        print("\nChunks without detected text fields:")

        for chunk_id in missing_text:
            print(chunk_id)

    print("\nCONTENT AUDIT COMPLETE")


if __name__ == "__main__":
    main()
