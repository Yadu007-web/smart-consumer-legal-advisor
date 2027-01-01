import json
import re
import sys
from pathlib import Path
from collections import defaultdict

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

KB_PATH = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "integrated"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

FAISS_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "vector_store"
    / "faiss_v1"
)

FAISS_INDEX_PATH = FAISS_DIR / "legal_knowledge_base.index"
FAISS_MAPPING_PATH = FAISS_DIR / "faiss_row_mapping.json"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "hybrid_v3"
)

OUTPUT_PATH = OUTPUT_DIR / "hybrid_retrieval_results_v3.json"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_MAX_LENGTH = 256

FAISS_TOP_K = 20
BM25_TOP_K = 20
FINAL_TOP_K = 10

# Standard RRF constant
RRF_K = 60


# ============================================================
# TEST QUERIES
# ============================================================

TEST_QUERIES = [
    {
        "query_id": "HYBRID_001",
        "query": (
            "The seller refused to refund my money "
            "after delivering a defective mobile phone."
        ),
    },
    {
        "query_id": "HYBRID_002",
        "query": (
            "Can I file a consumer complaint from my current "
            "place of residence?"
        ),
    },
    {
        "query_id": "HYBRID_003",
        "query": (
            "The manufacturer is refusing to honour the "
            "warranty on my defective product."
        ),
    },
    {
        "query_id": "HYBRID_004",
        "query": (
            "The shopkeeper charged me more than the "
            "displayed price of the product."
        ),
    },
    {
        "query_id": "HYBRID_005",
        "query": (
            "What is the time limit for filing a consumer "
            "complaint after discovering a defect?"
        ),
    },
    {
        "query_id": "HYBRID_006",
        "query": (
            "Money was debited from my bank account through "
            "an unauthorized transaction. What can I do?"
        ),
    },
]


# ============================================================
# JSON HELPERS
# ============================================================

def load_json(path):
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def find_chunk_records(data):
    """
    Find the list of chunk dictionaries in the KB JSON.
    """

    if isinstance(data, list):
        if data and all(isinstance(x, dict) for x in data):
            if any(
                key in data[0]
                for key in ["chunk_id", "id"]
            ):
                return data

        for item in data:
            if isinstance(item, (dict, list)):
                found = find_chunk_records(item)
                if found is not None:
                    return found

    elif isinstance(data, dict):
        for value in data.values():
            if isinstance(value, (dict, list)):
                found = find_chunk_records(value)
                if found is not None:
                    return found

    return None


def get_chunk_id(record):
    return (
        record.get("chunk_id")
        or record.get("id")
        or record.get("record_id")
    )


def get_chunk_text(record):
    """
    Extract the actual textual content of a chunk.
    Retrieval-context metadata is not used as a substitute
    for missing legal content.
    """

    preferred_fields = [
        "chunk_text",
        "text",
        "content",
        "section_text",
        "rule_text",
        "answer",
        "full_text",
        "body",
    ]

    for field in preferred_fields:
        value = record.get(field)

        if isinstance(value, str) and value.strip():
            return value.strip()

    return ""


# ============================================================
# FAISS MAPPING HELPERS
# ============================================================

def find_mapping_records(data):
    """
    Supports common mapping structures:
    - list of row dictionaries
    - dictionary containing a list of mappings
    - dictionary keyed by chunk ID
    """

    if isinstance(data, list):
        if data and all(isinstance(x, dict) for x in data):
            if any(
                "chunk_id" in x or "id" in x
                for x in data
            ):
                return data

        for item in data:
            if isinstance(item, (dict, list)):
                found = find_mapping_records(item)
                if found is not None:
                    return found

    elif isinstance(data, dict):
        for key in [
            "mappings",
            "rows",
            "records",
            "row_mapping",
            "faiss_row_mapping",
        ]:
            value = data.get(key)

            if isinstance(value, list):
                return value

        # Handle dictionaries keyed by chunk ID.
        if data and all(isinstance(v, dict) for v in data.values()):
            if any(
                "row" in v or "faiss_row" in v
                for v in data.values()
            ):
                records = []

                for chunk_id, value in data.items():
                    item = dict(value)
                    item.setdefault("chunk_id", chunk_id)
                    records.append(item)

                return records

        for value in data.values():
            if isinstance(value, (dict, list)):
                found = find_mapping_records(value)
                if found is not None:
                    return found

    return None


def get_mapping_chunk_id(record):
    return (
        record.get("chunk_id")
        or record.get("id")
        or record.get("record_id")
    )


def get_mapping_row(record, fallback):
    for key in ["row", "faiss_row", "index", "vector_row"]:
        value = record.get(key)

        if isinstance(value, int):
            return value

    return fallback


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):
    """
    Simple deterministic tokenizer for BM25.
    Preserves section numbers and rule references.
    """

    return re.findall(
        r"[a-zA-Z]+(?:'[a-zA-Z]+)?|\d+(?:\([a-zA-Z0-9]+\))*",
        text.lower()
    )


# ============================================================
# CHUNK CLASSIFICATION
# ============================================================

def classify_chunk(record, text):
    """
    Technical classification only.
    This does NOT establish legal relevance or applicability.
    """

    lower_text = text.lower()

    retrieval_markers = [
        "these expressions are retrieval context only",
        "retrieval context only",
    ]

    if any(marker in lower_text for marker in retrieval_markers):
        return "RETRIEVAL_ONLY"

    chunk_type = str(
        record.get("chunk_type", "")
    ).lower()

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
        return "PRIMARY_LEGAL_SOURCE"

    if chunk_type == "general_qa":
        return "SUPPORTING_GUIDANCE_CANDIDATE"

    return "OTHER_CANDIDATE"


# ============================================================
# INITIALIZATION
# ============================================================

def initialize():

    print("=" * 72)
    print("HYBRID RETRIEVAL V3")
    print("=" * 72)

    print("\n[1] Loading knowledge base...")

    kb_data = load_json(KB_PATH)
    chunks = find_chunk_records(kb_data)

    if not chunks:
        raise ValueError(
            "Could not locate chunk records in the knowledge-base JSON."
        )

    chunk_lookup = {}

    for record in chunks:
        chunk_id = get_chunk_id(record)

        if chunk_id:
            chunk_lookup[chunk_id] = record

    print(f"Knowledge-base records: {len(chunk_lookup)}")

    print("\n[2] Loading FAISS row mapping...")

    mapping_data = load_json(FAISS_MAPPING_PATH)
    mapping_records = find_mapping_records(mapping_data)

    if not mapping_records:
        raise ValueError(
            "Could not locate row mappings in faiss_row_mapping.json."
        )

    mapping_records = sorted(
        mapping_records,
        key=lambda x: get_mapping_row(
            x,
            mapping_records.index(x)
        )
    )

    ordered_records = []

    for fallback_row, mapping in enumerate(mapping_records):

        chunk_id = get_mapping_chunk_id(mapping)

        if not chunk_id:
            raise ValueError(
                f"Missing chunk ID in mapping row {fallback_row}"
            )

        if chunk_id not in chunk_lookup:
            raise ValueError(
                f"Mapped chunk not found in KB: {chunk_id}"
            )

        record = chunk_lookup[chunk_id]
        text = get_chunk_text(record)

        if not text:
            raise ValueError(
                f"Chunk has no extractable text: {chunk_id}"
            )

        ordered_records.append({
            "row": get_mapping_row(mapping, fallback_row),
            "chunk_id": chunk_id,
            "record": record,
            "text": text,
        })

    expected_rows = list(range(len(ordered_records)))
    actual_rows = [x["row"] for x in ordered_records]

    if actual_rows != expected_rows:
        raise ValueError(
            "FAISS mapping rows are not sequential from zero. "
            f"First rows: {actual_rows[:10]}"
        )

    print(f"Mapped embedding-eligible chunks: {len(ordered_records)}")

    print("\n[3] Loading FAISS index...")

    index = faiss.read_index(str(FAISS_INDEX_PATH))

    if index.ntotal != len(ordered_records):
        raise ValueError(
            f"FAISS count mismatch: index={index.ntotal}, "
            f"mapping={len(ordered_records)}"
        )

    print(f"FAISS vectors: {index.ntotal}")
    print(f"Vector dimension: {index.d}")

    print("\n[4] Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)
    model.max_seq_length = MODEL_MAX_LENGTH

    if model.get_sentence_embedding_dimension() != index.d:
        raise ValueError("Embedding model and FAISS dimensions differ.")

    print(f"Model: {MODEL_NAME}")
    print(f"Maximum sequence length: {MODEL_MAX_LENGTH}")

    print("\n[5] Building BM25 corpus...")

    tokenized_corpus = [
        tokenize(item["text"])
        for item in ordered_records
    ]

    if any(not tokens for tokens in tokenized_corpus):
        raise ValueError(
            "At least one chunk produced an empty BM25 token list."
        )

    bm25 = BM25Okapi(tokenized_corpus)

    print(f"BM25 documents: {len(tokenized_corpus)}")

    return index, model, bm25, ordered_records


# ============================================================
# FAISS RETRIEVAL
# ============================================================

def retrieve_faiss(query, index, model, ordered_records):

    query_vector = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")

    scores, rows = index.search(
        query_vector,
        min(FAISS_TOP_K, index.ntotal)
    )

    results = []

    for rank, (score, row) in enumerate(
        zip(scores[0], rows[0]),
        start=1
    ):

        if row < 0:
            continue

        item = ordered_records[int(row)]

        results.append({
            "chunk_id": item["chunk_id"],
            "rank": rank,
            "score": float(score),
        })

    return results


# ============================================================
# BM25 RETRIEVAL
# ============================================================

def retrieve_bm25(query, bm25, ordered_records):

    query_tokens = tokenize(query)
    scores = bm25.get_scores(query_tokens)

    top_indices = np.argsort(scores)[::-1][
        :min(BM25_TOP_K, len(scores))
    ]

    results = []

    for rank, index_value in enumerate(top_indices, start=1):

        index_value = int(index_value)
        score = float(scores[index_value])

        item = ordered_records[index_value]

        results.append({
            "chunk_id": item["chunk_id"],
            "rank": rank,
            "score": score,
        })

    return results


# ============================================================
# RECIPROCAL RANK FUSION
# ============================================================

def reciprocal_rank_fusion(faiss_results, bm25_results):

    combined = {}

    for source_name, results in [
        ("FAISS", faiss_results),
        ("BM25", bm25_results),
    ]:

        for result in results:

            chunk_id = result["chunk_id"]

            if chunk_id not in combined:
                combined[chunk_id] = {
                    "chunk_id": chunk_id,
                    "rrf_score": 0.0,
                    "faiss_rank": None,
                    "faiss_score": None,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "best_rank": result["rank"],
                }

            entry = combined[chunk_id]

            entry["rrf_score"] += (
                1.0 / (RRF_K + result["rank"])
            )

            entry["best_rank"] = min(
                entry["best_rank"],
                result["rank"]
            )

            if source_name == "FAISS":
                entry["faiss_rank"] = result["rank"]
                entry["faiss_score"] = result["score"]

            else:
                entry["bm25_rank"] = result["rank"]
                entry["bm25_score"] = result["score"]

    fused = list(combined.values())

    fused.sort(
        key=lambda x: (
            -x["rrf_score"],
            x["best_rank"],
            x["chunk_id"],
        )
    )

    for rank, item in enumerate(fused, start=1):
        item["fusion_rank"] = rank

    return fused


# ============================================================
# QUERY EXECUTION
# ============================================================

def run_query(
    query_item,
    index,
    model,
    bm25,
    ordered_records
):

    query_id = query_item["query_id"]
    query = query_item["query"]

    print("\n" + "=" * 72)
    print(f"{query_id}")
    print("=" * 72)
    print(f"Query: {query}")

    faiss_results = retrieve_faiss(
        query,
        index,
        model,
        ordered_records
    )

    bm25_results = retrieve_bm25(
        query,
        bm25,
        ordered_records
    )

    fused_results = reciprocal_rank_fusion(
        faiss_results,
        bm25_results
    )

    record_lookup = {
        item["chunk_id"]: item
        for item in ordered_records
    }

    final_candidates = []
    excluded_candidates = []

    for result in fused_results:

        item = record_lookup[result["chunk_id"]]
        record = item["record"]
        text = item["text"]

        candidate_type = classify_chunk(record, text)

        enriched = {
            **result,
            "chunk_type": record.get("chunk_type"),
            "source_document": record.get("source_document"),
            "parent_chunk_id": record.get("parent_chunk_id"),
            "candidate_type": candidate_type,
            "text": text,
        }

        if candidate_type == "RETRIEVAL_ONLY":
            excluded_candidates.append(enriched)
            continue

        final_candidates.append(enriched)

        if len(final_candidates) >= FINAL_TOP_K:
            break

    print("\nFAISS top results:")
    for result in faiss_results[:5]:
        print(
            f"  {result['rank']:>2}. "
            f"{result['chunk_id']} "
            f"(score={result['score']:.4f})"
        )

    print("\nBM25 top results:")
    for result in bm25_results[:5]:
        print(
            f"  {result['rank']:>2}. "
            f"{result['chunk_id']} "
            f"(score={result['score']:.4f})"
        )

    print("\nHYBRID RESULTS — TOP EVIDENCE CANDIDATES")

    for result in final_candidates:

        print("\n" + "-" * 64)
        print(
            f"FUSION RANK: {result['fusion_rank']} | "
            f"RRF: {result['rrf_score']:.6f}"
        )

        print(f"CHUNK: {result['chunk_id']}")
        print(f"TYPE: {result['candidate_type']}")
        print(f"SOURCE: {result['source_document']}")
        print(f"FAISS RANK: {result['faiss_rank']}")
        print(f"BM25 RANK: {result['bm25_rank']}")

        print("TEXT:")
        print(result["text"][:900])

    print(
        f"\nRetrieval-only chunks excluded: "
        f"{len(excluded_candidates)}"
    )

    return {
        "query_id": query_id,
        "query": query,
        "faiss_results": faiss_results,
        "bm25_results": bm25_results,
        "fused_results": fused_results,
        "final_evidence_candidates": final_candidates,
        "excluded_retrieval_only": excluded_candidates,
        "evaluation_status": "PRELIMINARY_NOT_HUMAN_VERIFIED",
    }


# ============================================================
# MAIN
# ============================================================

def main():

    try:
        index, model, bm25, ordered_records = initialize()

        all_results = []

        for query_item in TEST_QUERIES:

            result = run_query(
                query_item,
                index,
                model,
                bm25,
                ordered_records
            )

            all_results.append(result)

        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        output = {
            "version": "HYBRID_RETRIEVAL_V3",
            "embedding_model": MODEL_NAME,
            "embedding_max_sequence_length": MODEL_MAX_LENGTH,
            "faiss_index_type": "IndexFlatIP",
            "faiss_vectors": index.ntotal,
            "bm25_documents": len(ordered_records),
            "rrf_constant": RRF_K,
            "faiss_top_k": FAISS_TOP_K,
            "bm25_top_k": BM25_TOP_K,
            "final_top_k": FINAL_TOP_K,
            "evaluation_status": (
                "PRELIMINARY_NOT_HUMAN_VERIFIED"
            ),
            "queries": all_results,
        }

        with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(
                output,
                f,
                indent=2,
                ensure_ascii=False
            )

        print("\n" + "=" * 72)
        print("HYBRID RETRIEVAL V3 COMPLETE")
        print("=" * 72)

        print(f"Queries processed: {len(all_results)}")
        print(f"FAISS vectors: {index.ntotal}")
        print(f"BM25 documents: {len(ordered_records)}")
        print(f"Output: {OUTPUT_PATH}")

        print(
            "\nIMPORTANT: Retrieval rankings are candidate results. "
            "They do not establish legal relevance, applicability, "
            "or current legal status."
        )

    except Exception as exc:

        print("\nERROR:", str(exc))
        print(
            "\nNo changes were made to the existing FAISS index "
            "or knowledge-base files."
        )

        sys.exit(1)


if __name__ == "__main__":
    main()