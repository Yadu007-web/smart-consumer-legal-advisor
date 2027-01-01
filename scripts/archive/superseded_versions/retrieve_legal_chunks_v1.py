
import argparse
import json
import sys
from pathlib import Path

import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INDEX_PATH = (
    ROOT
    / "data/knowledge_base/vector_store/faiss_v1/legal_knowledge_base.index"
)

MAPPING_PATH = (
    ROOT
    / "data/knowledge_base/vector_store/faiss_v1/faiss_row_mapping.json"
)

CHUNKS_PATH = (
    ROOT
    / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MODEL_MAX_LENGTH = 256

DEFAULT_TOP_K = 5


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

def load_chunks():

    print("[1] Loading legal knowledge chunks...")

    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        records = data

    elif isinstance(data, dict):
        records = data.get("chunks", data.get("records"))

        if records is None:
            raise ValueError(
                "Could not identify chunk records in the JSON file."
            )

    else:
        raise ValueError("Unexpected knowledge-base JSON structure.")

    chunk_lookup = {}

    for chunk in records:

        chunk_id = chunk.get("chunk_id")

        if not chunk_id:
            continue

        text = (
            chunk.get("text")
            or chunk.get("chunk_text")
            or chunk.get("content")
        )

        chunk_lookup[chunk_id] = {
            "text": text,
            "chunk_type": chunk.get("chunk_type"),
            "source_document": chunk.get("source_document"),
            "parent_chunk_id": (
                chunk.get("parent_id")
                or chunk.get("parent_chunk_id")
            ),
        }

    print(f"    Loaded records: {len(records)}")
    print(f"    Indexed chunk IDs: {len(chunk_lookup)}")

    return chunk_lookup


# ============================================================
# LOAD FAISS INDEX AND ROW MAPPING
# ============================================================

def load_vector_store():

    print("\n[2] Loading FAISS vector index...")

    if not INDEX_PATH.exists():
        raise FileNotFoundError(INDEX_PATH)

    if not MAPPING_PATH.exists():
        raise FileNotFoundError(MAPPING_PATH)

    index = faiss.read_index(str(INDEX_PATH))

    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    rows = mapping["rows"]

    if index.ntotal != len(rows):
        raise ValueError(
            f"Index/mapping mismatch: "
            f"{index.ntotal} vectors vs {len(rows)} rows."
        )

    if index.d != 384:
        raise ValueError(
            f"Unexpected FAISS dimension: {index.d}"
        )

    print(f"    Index vectors: {index.ntotal}")
    print(f"    Dimensions: {index.d}")
    print(f"    Index type: {type(index).__name__}")

    return index, rows


# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

def load_model():

    print("\n[3] Loading embedding model...")

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu"
    )

    model.max_seq_length = MODEL_MAX_LENGTH

    dimension = model.get_sentence_embedding_dimension()

    if dimension != 384:
        raise ValueError(
            f"Unexpected model dimension: {dimension}"
        )

    print(f"    Model: {MODEL_NAME}")
    print(f"    Maximum sequence length: {model.max_seq_length}")
    print(f"    Embedding dimension: {dimension}")

    return model


# ============================================================
# RETRIEVAL FUNCTION
# ============================================================

def retrieve(query, index, rows, model, chunk_lookup, top_k=5):

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    # Generate normalized query embedding.
    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    query_vector = np.ascontiguousarray(
        query_vector,
        dtype=np.float32
    )

    # Search FAISS.
    scores, indices = index.search(
        query_vector,
        min(top_k, index.ntotal)
    )

    results = []

    for rank, (score, row_index) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if row_index < 0:
            continue

        metadata = rows[int(row_index)]

        chunk_id = metadata["chunk_id"]

        chunk_data = chunk_lookup.get(chunk_id)

        if chunk_data is None:
            raise ValueError(
                f"Chunk missing from source dataset: {chunk_id}"
            )

        results.append({
            "rank": rank,
            "chunk_id": chunk_id,
            "chunk_type": (
                metadata.get("chunk_type")
                or chunk_data.get("chunk_type")
            ),
            "source_document": (
                metadata.get("source_document")
                or chunk_data.get("source_document")
            ),
            "parent_chunk_id": (
                metadata.get("parent_chunk_id")
                or chunk_data.get("parent_chunk_id")
            ),
            "similarity_score": round(float(score), 6),
            "text": chunk_data["text"],
        })

    return results


# ============================================================
# DISPLAY RESULTS
# ============================================================

def display_results(query, results):

    print("\n" + "=" * 75)
    print("USER QUERY")
    print("=" * 75)

    print(query)

    print("\n" + "=" * 75)
    print("RETRIEVED LEGAL CHUNKS")
    print("=" * 75)

    for result in results:

        print(f"\nRANK: {result['rank']}")
        print(f"CHUNK ID: {result['chunk_id']}")
        print(f"TYPE: {result['chunk_type']}")
        print(f"SOURCE: {result['source_document']}")
        print(f"PARENT: {result['parent_chunk_id']}")
        print(f"SIMILARITY: {result['similarity_score']}")

        print("\nCONTENT:")
        print(result["text"] or "[NO TEXT AVAILABLE]")

        print("\n" + "-" * 75)

    print(
        "\nNote: Similarity scores indicate semantic similarity, "
        "not legal correctness or certainty."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="FAISS legal knowledge-base retrieval"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of chunks to retrieve (default: 5)"
    )

    args = parser.parse_args()

    try:

        chunk_lookup = load_chunks()

        index, rows = load_vector_store()

        model = load_model()

        print("\n" + "=" * 75)
        print("LEGAL KNOWLEDGE RETRIEVAL READY")
        print("=" * 75)

        while True:

            print("\nEnter a consumer complaint or legal question.")
            print("Type 'exit' to stop.")

            query = input("\nQuery: ").strip()

            if query.lower() in {"exit", "quit"}:
                print("\nRetrieval session ended.")
                break

            if not query:
                print("Please enter a valid query.")
                continue

            results = retrieve(
                query=query,
                index=index,
                rows=rows,
                model=model,
                chunk_lookup=chunk_lookup,
                top_k=args.top_k
            )

            display_results(query, results)

    except Exception as e:

        print("\nERROR:", str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
