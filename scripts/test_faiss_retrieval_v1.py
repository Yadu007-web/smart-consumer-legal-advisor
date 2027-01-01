import json
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INDEX_FILE = (
    ROOT / "data/knowledge_base/vector_store/faiss_v1/"
    "legal_knowledge_base.index"
)

MAPPING_FILE = (
    ROOT / "data/knowledge_base/vector_store/faiss_v1/"
    "faiss_row_mapping.json"
)

MODEL_LIMIT = 256
TOP_K = 10


TEST_QUERIES = [
    "The seller refused to refund my money after delivering a defective mobile phone.",

    "Can I file a consumer complaint from my current place of residence?",

    "What is the time limit for filing a consumer case?",

    "The online marketplace delivered a product different from what was advertised.",

    "A company is refusing to honour the warranty on my product.",

    "The seller charged me more than the displayed price.",

    "What compensation can I claim for deficiency in service?",

    "How can I appeal against a District Consumer Commission order?",

    "A bank has not resolved my complaint about an unauthorised transaction.",

    "What are my rights when an e-commerce seller refuses to accept a return?"
]


def main():

    print("=" * 80)
    print("FAISS SEMANTIC RETRIEVAL TEST V1")
    print("=" * 80)

    for file in [INDEX_FILE, MAPPING_FILE]:
        if not file.exists():
            raise FileNotFoundError(file)

    print("\n[1] Loading FAISS index...")

    index = faiss.read_index(str(INDEX_FILE))

    with open(MAPPING_FILE, encoding="utf-8") as f:
        mapping = json.load(f)

    rows = mapping["rows"]

    if index.ntotal != len(rows):
        raise ValueError("Index and mapping count mismatch.")

    print("Vectors:", index.ntotal)
    print("Dimensions:", index.d)

    print("\n[2] Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = MODEL_LIMIT

    print("Model:", MODEL_NAME)

    print("\n[3] Running retrieval queries...")

    results = []

    for query_number, query in enumerate(TEST_QUERIES, 1):

        print("\n" + "=" * 80)
        print(f"QUERY {query_number}")
        print("=" * 80)

        print("Query:", query)

        query_vector = model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        query_vector = np.ascontiguousarray(
            query_vector,
            dtype=np.float32
        )

        scores, indices = index.search(
            query_vector,
            TOP_K
        )

        query_results = []

        for rank, (score, row_id) in enumerate(
            zip(scores[0], indices[0]), 1
        ):

            if row_id < 0:
                continue

            item = rows[int(row_id)]

            result = {
                "rank": rank,
                "chunk_id": item["chunk_id"],
                "chunk_type": item.get("chunk_type"),
                "source_document": item.get("source_document"),
                "parent_chunk_id": item.get("parent_chunk_id"),
                "similarity_score": round(float(score), 6)
            }

            query_results.append(result)

            print(f"\nRank: {rank}")
            print("Chunk ID:", result["chunk_id"])
            print("Type:", result["chunk_type"])
            print("Source:", result["source_document"])
            print("Parent:", result["parent_chunk_id"])
            print("Similarity:", result["similarity_score"])

        results.append({
            "query_id": f"FAISS_TEST_{query_number:03d}",
            "query": query,
            "top_k": query_results
        })

    print("\n[4] Saving retrieval results...")

    output_dir = (
        ROOT / "data/knowledge_base/evaluation/faiss_v1"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "faiss_retrieval_results_v1.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(
            results,
            f,
            ensure_ascii=False,
            indent=2
        )

    print("\n" + "=" * 80)
    print("RETRIEVAL TEST COMPLETE")
    print("=" * 80)

    print("Queries:", len(TEST_QUERIES))
    print("Top K:", TOP_K)
    print("Results saved:", output_file)


if __name__ == "__main__":
    main()