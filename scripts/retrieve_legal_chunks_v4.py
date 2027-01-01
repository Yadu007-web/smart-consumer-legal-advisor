import json
import time
from pathlib import Path
from sentence_transformers import CrossEncoder


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

KB_PATH = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v3.json"
)

V3_PATH = (
    ROOT / "data/knowledge_base/evaluation/hybrid_v3/"
    "hybrid_retrieval_results_v3.json"
)

OUTPUT_DIR = (
    ROOT / "data/knowledge_base/evaluation/hybrid_v4"
)

OUTPUT_PATH = OUTPUT_DIR / "hybrid_retrieval_results_v4.json"

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

DEVICE = "cpu"

RERANK_TOP_K = 10

# Use the complete fused candidate pool, not just V3's top 10.
MAX_CANDIDATES = 30

BATCH_SIZE = 16


# ============================================================
# HELPERS
# ============================================================

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def is_retrieval_only(text):
    normalized = text.lower()

    markers = [
        "these expressions are retrieval context only",
        "expressions are retrieval context only",
    ]

    return any(marker in normalized for marker in markers)


def classify_candidate(record):
    chunk_type = record.get("chunk_type", "")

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
# LOAD DATA
# ============================================================

print("=" * 70)
print("HYBRID RETRIEVAL V4 - CROSS ENCODER RERANKING")
print("=" * 70)

print("\n[1] Loading knowledge base...")

kb = load_json(KB_PATH)

text_lookup = {
    record["chunk_id"]: record
    for record in kb
    if record.get("embedding_eligible") is True
}

print("Eligible KB records:", len(text_lookup))


print("\n[2] Loading V3 retrieval results...")

v3_data = load_json(V3_PATH)

print("Queries:", len(v3_data["queries"]))


# ============================================================
# LOAD CROSS ENCODER
# ============================================================

print("\n[3] Loading cross-encoder model...")
print("Model:", MODEL_NAME)
print("Device:", DEVICE)

start = time.time()

model = CrossEncoder(
    MODEL_NAME,
    max_length=512,
    device=DEVICE
)

print("Model loaded in {:.2f} seconds".format(
    time.time() - start
))


# ============================================================
# RERANK EACH QUERY
# ============================================================

v4_queries = []

for query_number, query_data in enumerate(
    v3_data["queries"], start=1
):

    query_id = query_data["query_id"]
    query_text = query_data["query"]

    print("\n" + "=" * 70)
    print("QUERY", query_number, "-", query_id)
    print("=" * 70)

    fused_results = query_data["fused_results"]

    # Keep the top 30 candidates from RRF.
    candidates = fused_results[:MAX_CANDIDATES]

    rerank_pairs = []
    candidate_records = []
    excluded = []

    for candidate in candidates:

        chunk_id = candidate["chunk_id"]

        kb_record = text_lookup.get(chunk_id)

        if kb_record is None:
            excluded.append({
                "chunk_id": chunk_id,
                "reason": "NOT_FOUND_IN_ELIGIBLE_KB"
            })
            continue

        text = kb_record.get("text", "")

        if not text.strip():
            excluded.append({
                "chunk_id": chunk_id,
                "reason": "EMPTY_TEXT"
            })
            continue

        if not text:
            excluded.append({
                "chunk_id": chunk_id,
                "reason": "EMPTY_TEXT"
            })
            continue

        if is_retrieval_only(text):
            excluded.append({
                "chunk_id": chunk_id,
                "reason": "RETRIEVAL_ONLY"
            })
            continue

        rerank_pairs.append([
            query_text,
            text
        ])

        merged = dict(candidate)

        merged.update({
            "chunk_type": kb_record.get("chunk_type"),
            "source_document": kb_record.get("source_document"),
            "source_version": kb_record.get("source_version"),
            "source_pages": kb_record.get("source_pages"),
            "parent_chunk_id": kb_record.get("parent_chunk_id"),
            "candidate_type": classify_candidate(kb_record),
            "text": text
        })

        candidate_records.append(merged)

    print("Fused candidates:", len(fused_results))
    print("Candidates selected:", len(candidates))
    print("Candidates eligible for reranking:", len(candidate_records))
    print("Candidates excluded:", len(excluded))

    if not rerank_pairs:
        print("WARNING: No candidates available for reranking.")
        continue

    # --------------------------------------------------------
    # CROSS-ENCODER SCORING
    # --------------------------------------------------------

    print("\nScoring candidates...")

    start = time.time()

    scores = model.predict(
        rerank_pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=False
    )

    print("Scoring completed in {:.2f} seconds".format(
        time.time() - start
    ))

    # --------------------------------------------------------
    # ATTACH SCORES
    # --------------------------------------------------------

    for record, score in zip(candidate_records, scores):

        record["cross_encoder_score"] = float(score)

    # Higher cross-encoder score = higher relevance estimate.
    reranked = sorted(
        candidate_records,
        key=lambda x: (
            -x["cross_encoder_score"],
            x["fusion_rank"],
            x["chunk_id"]
        )
    )

    # Assign new ranking.
    for rank, record in enumerate(reranked, start=1):
        record["rerank_rank"] = rank

    final_results = reranked[:RERANK_TOP_K]

    print("\nTOP 5 RERANKED RESULTS")

    for record in final_results[:5]:

        print(
            record["rerank_rank"],
            record["chunk_id"],
            "Score:",
            round(record["cross_encoder_score"], 4),
            "| V3 rank:",
            record["fusion_rank"],
            "|",
            record["candidate_type"]
        )

    v4_queries.append({
        "query_id": query_id,
        "query": query_text,

        "candidate_count": len(candidates),
        "reranked_candidate_count": len(candidate_records),

        "excluded_candidates": excluded,

        "final_reranked_results": final_results,

        "all_reranked_candidates": reranked,

        "evaluation_status":
            "PRELIMINARY_NOT_HUMAN_VERIFIED"
    })


# ============================================================
# SAVE RESULTS
# ============================================================

output = {
    "version": "hybrid_retrieval_v4",

    "embedding_model": v3_data["embedding_model"],

    "cross_encoder_model": MODEL_NAME,

    "cross_encoder_device": DEVICE,

    "cross_encoder_max_length": 512,

    "candidate_generation": "FAISS + BM25 + Reciprocal Rank Fusion",

    "reranking_method": "CrossEncoder",

    "rrf_candidate_limit": MAX_CANDIDATES,

    "rerank_top_k": RERANK_TOP_K,

    "original_faiss_index_modified": False,

    "original_knowledge_base_modified": False,

    "evaluation_status":
        "PRELIMINARY_NOT_HUMAN_VERIFIED",

    "queries": v4_queries
}

save_json(OUTPUT_PATH, output)

print("\n" + "=" * 70)
print("V4 RERANKING COMPLETE")
print("=" * 70)

print("Queries processed:", len(v4_queries))
print("Output:", OUTPUT_PATH)
print("Original KB unchanged.")
print("Original FAISS index unchanged.")