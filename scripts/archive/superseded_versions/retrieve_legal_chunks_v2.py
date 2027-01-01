import argparse
import json
import sys
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INDEX_PATH = (
    ROOT / "data/knowledge_base/vector_store/faiss_v1/"
    "legal_knowledge_base.index"
)

MAPPING_PATH = (
    ROOT / "data/knowledge_base/vector_store/faiss_v1/"
    "faiss_row_mapping.json"
)

CHUNKS_PATH = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MODEL_MAX_LENGTH = 256

CANDIDATE_TOP_K = 10

FINAL_TOP_K = 5


# ============================================================
# LOAD KNOWLEDGE BASE
# ============================================================

def load_chunks():

    print("[1] Loading knowledge base...")

    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, list):
        records = data

    elif isinstance(data, dict):
        records = data.get("chunks", data.get("records"))

        if records is None:
            raise ValueError("Unknown knowledge-base structure.")

    else:
        raise ValueError("Invalid knowledge-base format.")

    lookup = {}

    for chunk in records:

        chunk_id = chunk.get("chunk_id")

        if not chunk_id:
            continue

        text = (
            chunk.get("text")
            or chunk.get("chunk_text")
            or chunk.get("content")
        )

        lookup[chunk_id] = {
            "text": text,
            "chunk_type": chunk.get("chunk_type"),
            "source_document": chunk.get("source_document"),
            "parent_chunk_id": (
                chunk.get("parent_id")
                or chunk.get("parent_chunk_id")
            ),
        }

    print(f"    Records loaded: {len(records)}")
    print(f"    Chunk lookup entries: {len(lookup)}")

    return lookup


# ============================================================
# LOAD FAISS
# ============================================================

def load_faiss():

    print("\n[2] Loading FAISS index...")

    index = faiss.read_index(str(INDEX_PATH))

    with open(MAPPING_PATH, "r", encoding="utf-8") as f:
        mapping = json.load(f)

    rows = mapping["rows"]

    if index.ntotal != len(rows):
        raise ValueError("FAISS index and mapping count mismatch.")

    if index.d != 384:
        raise ValueError("Unexpected FAISS dimension.")

    print(f"    Vectors: {index.ntotal}")
    print(f"    Dimensions: {index.d}")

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

    if model.get_embedding_dimension() != 384:
        raise ValueError("Unexpected embedding dimension.")

    print(f"    Model: {MODEL_NAME}")
    print(f"    Maximum sequence length: {MODEL_MAX_LENGTH}")

    return model


# ============================================================
# CLASSIFY RETRIEVED CHUNKS
# ============================================================

def classify_chunk(chunk_type, text):

    text_lower = (text or "").lower()

    # Retrieval-only context must never become legal evidence.
    retrieval_only_markers = [
        "these expressions are retrieval context only",
        "these search expressions are retrieval context only",
    ]

    if any(marker in text_lower for marker in retrieval_only_markers):

        return {
            "category": "RETRIEVAL_ONLY",
            "is_legal_evidence": False
        }

    # Primary legal materials.
    primary_types = {
        "legal_section",
        "legal_subsection",
        "legal_subclause",
        "legal_definition",
        "legal_rule",
        "ecommerce_rule",
        "ecommerce_rule_subsection",
        "consumer_commission_rule",
    }

    if chunk_type in primary_types:

        return {
            "category": "PRIMARY_LEGAL_SOURCE",
            "is_legal_evidence": True
        }

    # GeneralQA provides explanations and procedural guidance.
    if chunk_type == "general_qa":

        return {
            "category": "SUPPORTING_LEGAL_GUIDANCE",
            "is_legal_evidence": True
        }

    # Unknown types are not automatically treated as legal evidence.
    return {
        "category": "UNCLASSIFIED",
        "is_legal_evidence": False
    }


# ============================================================
# RETRIEVE AND FILTER
# ============================================================

def retrieve(
    query,
    index,
    rows,
    model,
    chunk_lookup,
    candidate_top_k=CANDIDATE_TOP_K,
    final_top_k=FINAL_TOP_K
):

    if not query.strip():
        raise ValueError("Query cannot be empty.")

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

    scores, indices = index.search(
        query_vector,
        min(candidate_top_k, index.ntotal)
    )

    legal_results = []
    excluded_results = []

    for original_rank, (score, row_index) in enumerate(
        zip(scores[0], indices[0]),
        start=1
    ):

        if row_index < 0:
            continue

        metadata = rows[int(row_index)]

        chunk_id = metadata["chunk_id"]

        chunk = chunk_lookup.get(chunk_id)

        if chunk is None:
            raise ValueError(
                f"Missing source chunk: {chunk_id}"
            )

        text = chunk["text"] or ""

        chunk_type = (
            metadata.get("chunk_type")
            or chunk.get("chunk_type")
        )

        classification = classify_chunk(
            chunk_type,
            text
        )

        result = {
            "original_faiss_rank": original_rank,
            "chunk_id": chunk_id,
            "chunk_type": chunk_type,
            "source_document": (
                metadata.get("source_document")
                or chunk.get("source_document")
            ),
            "parent_chunk_id": (
                metadata.get("parent_chunk_id")
                or chunk.get("parent_chunk_id")
            ),
            "similarity_score": round(float(score), 6),
            "evidence_category": classification["category"],
            "is_legal_evidence": (
                classification["is_legal_evidence"]
            ),
            "text": text,
        }

        if classification["category"] == "RETRIEVAL_ONLY":

            excluded_results.append(result)

        elif classification["is_legal_evidence"]:

            legal_results.append(result)

        else:

            excluded_results.append(result)

    # Preserve original FAISS similarity order.
    legal_results.sort(
        key=lambda item: item["original_faiss_rank"]
    )

    # Add a new rank after evidence filtering.
    for rank, result in enumerate(
        legal_results[:final_top_k],
        start=1
    ):
        result["evidence_rank"] = rank

    return legal_results[:final_top_k], excluded_results


# ============================================================
# DISPLAY
# ============================================================

def display_results(query, results, excluded):

    print("\n" + "=" * 75)
    print("USER QUERY")
    print("=" * 75)

    print(query)

    print("\n" + "=" * 75)
    print("FILTERED LEGAL EVIDENCE")
    print("=" * 75)

    if not results:
        print("No usable legal evidence retrieved.")

    for result in results:

        print(f"\nEVIDENCE RANK: {result['evidence_rank']}")
        print(
            f"ORIGINAL FAISS RANK: "
            f"{result['original_faiss_rank']}"
        )

        print(f"CHUNK ID: {result['chunk_id']}")
        print(f"CATEGORY: {result['evidence_category']}")
        print(f"TYPE: {result['chunk_type']}")
        print(f"SOURCE: {result['source_document']}")
        print(f"PARENT: {result['parent_chunk_id']}")
        print(f"SCORE: {result['similarity_score']}")

        print("\nLEGAL CONTENT:")
        print(result["text"])

        print("\n" + "-" * 75)

    print("\n" + "=" * 75)
    print("EXCLUDED RESULTS")
    print("=" * 75)

    if not excluded:
        print("No chunks excluded.")

    for result in excluded:

        print(
            f"{result['chunk_id']} | "
            f"{result['evidence_category']} | "
            f"Original rank: {result['original_faiss_rank']}"
        )

    print("\n" + "=" * 75)
    print("RETRIEVAL SUMMARY")
    print("=" * 75)

    print(f"Usable legal evidence: {len(results)}")
    print(f"Excluded results: {len(excluded)}")

    print(
        "\nNote: Evidence classification is a filtering rule, "
        "not a verification of legal accuracy or current legal status."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--top-k",
        type=int,
        default=FINAL_TOP_K
    )

    args = parser.parse_args()

    if args.top_k < 1:
        raise ValueError("--top-k must be at least 1.")

    try:

        chunk_lookup = load_chunks()

        index, rows = load_faiss()

        model = load_model()

        print("\n" + "=" * 75)
        print("EVIDENCE-AWARE RETRIEVAL V2 READY")
        print("=" * 75)

        while True:

            query = input(
                "\nEnter legal query (or 'exit'): "
            ).strip()

            if query.lower() in {"exit", "quit"}:
                print("Session ended.")
                break

            if not query:
                print("Enter a valid query.")
                continue

            results, excluded = retrieve(
                query=query,
                index=index,
                rows=rows,
                model=model,
                chunk_lookup=chunk_lookup,
                candidate_top_k=max(
                    CANDIDATE_TOP_K,
                    args.top_k
                ),
                final_top_k=args.top_k
            )

            display_results(
                query,
                results,
                excluded
            )

    except Exception as error:

        print("\nERROR:", str(error))
        sys.exit(1)


if __name__ == "__main__":
    main()