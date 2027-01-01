import json
import re
import time
import urllib.request
import urllib.error

from pathlib import Path
from datetime import datetime
from collections import defaultdict

import faiss
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

QUERY = (
    "I bought a TV last year and its display is not working "
    "properly and its warranty is going to end next month "
    "and the company is not returning my calls. What should I do?"
)

# Deterministic query expansion.
# These queries improve candidate discovery.
# Final CrossEncoder ranking still uses the original question.

EXPANDED_QUERIES = [
    QUERY,

    "Consumer bought a television with a defective display. "
    "Definition of defect in goods under Consumer Protection Act 2019.",

    "Consumer complaint against manufacturer or seller for "
    "defective goods and failure to honour an express warranty.",

    "Deficiency in after sales service, repair service, "
    "customer support and failure to respond to consumer complaints.",

    "Consumer Commission remedies for defective goods including "
    "removal of defects, replacement and refund under Section 39.",

    "Consumer rights and remedies when a product develops a fault "
    "during its manufacturer's warranty period."
]

# Give the original question additional retrieval weight.
QUERY_WEIGHTS = [
    2.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0
]

# Embedding configuration
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MAX_LENGTH = 256

# Cross-encoder configuration
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CROSS_ENCODER_DEVICE = "cpu"
CROSS_ENCODER_MAX_LENGTH = 512

# LLM configuration
LLM_MODEL = "qwen3.5:4b"
OLLAMA_URL = "http://localhost:11434/api/chat"

TEMPERATURE = 0
NUM_CTX = 8192
NUM_PREDICT = 2500

# Retrieval configuration
FAISS_TOP_K_PER_QUERY = 30
BM25_TOP_K_PER_QUERY = 30

RRF_K = 60

MAX_CANDIDATES = 100

RERANK_TOP_K = 20

EVIDENCE_TOP_K = 8

# Limit supporting QA records in selected evidence.
MAX_GENERALQA_EVIDENCE = 2

BATCH_SIZE = 16

# Paths
KB_PATH = (
    ROOT
    / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

FAISS_INDEX_PATH = (
    ROOT
    / "data/knowledge_base/vector_store/faiss_v1/"
    / "legal_knowledge_base.index"
)

FAISS_MAPPING_PATH = (
    ROOT
    / "data/knowledge_base/vector_store/faiss_v1/"
    / "faiss_row_mapping.json"
)

OUTPUT_DIR = (
    ROOT
    / "data/knowledge_base/evaluation/"
    / "retrieval_to_generation_v2"
)

OUTPUT_FILE = OUTPUT_DIR / "retrieval_to_generation_result_v2.json"


# ============================================================
# JSON HELPERS
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path, data):

    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )


# ============================================================
# TOKENIZATION
# ============================================================

def tokenize(text):

    return re.findall(
        r"[a-z0-9]+",
        text.lower()
    )


# ============================================================
# FAISS ROW MAPPING
# ============================================================

def extract_mapping_records(data):

    records = []

    def walk(obj):

        if isinstance(obj, dict):

            chunk_id = obj.get("chunk_id")

            row = None

            for key in (
                "faiss_row",
                "row",
                "row_index",
                "index",
                "embedding_row",
            ):

                if key in obj:
                    row = obj[key]
                    break

            if (
                isinstance(chunk_id, str)
                and isinstance(row, int)
                and not isinstance(row, bool)
            ):

                records.append({
                    "row": row,
                    "chunk_id": chunk_id
                })

            for value in obj.values():
                walk(value)

        elif isinstance(obj, list):

            for item in obj:
                walk(item)

    walk(data)

    if not records:

        raise ValueError(
            "Could not identify FAISS row mappings."
        )

    unique = {}

    for record in records:

        row = record["row"]

        if row in unique:

            if unique[row]["chunk_id"] != record["chunk_id"]:

                raise ValueError(
                    f"Conflicting chunk IDs for FAISS row {row}"
                )

        unique[row] = record

    ordered = [
        unique[row]
        for row in sorted(unique)
    ]

    return ordered


# ============================================================
# KNOWLEDGE BASE
# ============================================================

def load_knowledge_base():

    kb = load_json(KB_PATH)

    lookup = {}

    for record in kb:

        if record.get("embedding_eligible") is not True:
            continue

        chunk_id = record.get("chunk_id")

        text = record.get("text", "")

        if not chunk_id:
            continue

        if not isinstance(text, str) or not text.strip():
            continue

        lookup[chunk_id] = record

    return lookup


def is_retrieval_only(text):

    normalized = text.lower()

    markers = [
        "these expressions are retrieval context only",
        "expressions are retrieval context only",
    ]

    return any(
        marker in normalized
        for marker in markers
    )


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
# MULTI-QUERY RECIPROCAL RANK FUSION
# ============================================================

def multi_query_rrf(all_rankings):

    """
    Combine FAISS and BM25 rankings from multiple queries.

    Original query receives weight 2.
    Each expansion receives weight 1.

    The original ranking positions are preserved.
    """

    scores = defaultdict(float)

    provenance = defaultdict(list)

    for ranking_data in all_rankings:

        query_index = ranking_data["query_index"]

        query_weight = ranking_data["query_weight"]

        query_label = ranking_data["query_label"]

        for source_name in ("FAISS", "BM25"):

            ranking = ranking_data[source_name.lower()]

            for rank, chunk_id in enumerate(
                ranking,
                start=1
            ):

                contribution = (
                    query_weight / (RRF_K + rank)
                )

                scores[chunk_id] += contribution

                provenance[chunk_id].append({

                    "query_index": query_index,

                    "query_label": query_label,

                    "source": source_name,

                    "rank": rank,

                    "weight": query_weight,

                    "contribution": contribution

                })

    fused = []

    for chunk_id, score in scores.items():

        fused.append({

            "chunk_id": chunk_id,

            "rrf_score": float(score),

            "retrieval_sources": provenance[chunk_id],

            "retrieval_query_count": len({

                item["query_index"]
                for item in provenance[chunk_id]

            })

        })

    fused.sort(
        key=lambda x: (
            -x["rrf_score"],
            x["chunk_id"]
        )
    )

    for rank, record in enumerate(
        fused,
        start=1
    ):

        record["fusion_rank"] = rank

    return fused


# ============================================================
# MULTI-QUERY HYBRID RETRIEVAL
# ============================================================

def retrieve_candidates(
    queries,
    embedding_model,
    faiss_index,
    mapping,
    bm25,
    corpus_ids
):

    all_rankings = []

    query_reports = []

    for query_index, query in enumerate(queries):

        query_weight = QUERY_WEIGHTS[query_index]

        print("\n" + "-" * 70)

        print(
            f"QUERY {query_index + 1}/{len(queries)}"
        )

        print("Weight:", query_weight)

        print("Text:", query)

        # ----------------------------------------
        # FAISS
        # ----------------------------------------

        query_vector = embedding_model.encode(

            [query],

            convert_to_numpy=True,

            normalize_embeddings=True,

            show_progress_bar=False

        ).astype("float32")

        distances, indices = faiss_index.search(

            query_vector,

            FAISS_TOP_K_PER_QUERY

        )

        faiss_results = [

            mapping[index]

            for index in indices[0]

            if index >= 0

        ]

        # ----------------------------------------
        # BM25
        # ----------------------------------------

        query_tokens = tokenize(query)

        bm25_scores = bm25.get_scores(
            query_tokens
        )

        bm25_indices = np.argsort(
            bm25_scores
        )[::-1][:BM25_TOP_K_PER_QUERY]

        bm25_results = [

            corpus_ids[index]

            for index in bm25_indices

            if bm25_scores[index] > 0

        ]

        print("FAISS results:", len(faiss_results))

        print("BM25 results:", len(bm25_results))

        all_rankings.append({

            "query_index": query_index,

            "query_label": (
                "ORIGINAL"
                if query_index == 0
                else f"EXPANSION_{query_index}"
            ),

            "query_weight": query_weight,

            "faiss": faiss_results,

            "bm25": bm25_results

        })

        query_reports.append({

            "query_index": query_index,

            "query": query,

            "weight": query_weight,

            "faiss_result_count": len(faiss_results),

            "bm25_result_count": len(bm25_results),

            "faiss_candidate_ids": faiss_results,

            "bm25_candidate_ids": bm25_results

        })

    # ----------------------------------------
    # FUSION
    # ----------------------------------------

    fused = multi_query_rrf(
        all_rankings
    )

    print("\nMULTI-QUERY FUSION")

    print("Unique fused candidates:", len(fused))

    print("\nTOP 15 FUSED CANDIDATES")

    for item in fused[:15]:

        print(

            item["fusion_rank"],

            item["chunk_id"],

            round(item["rrf_score"], 6),

            "| queries:",

            item["retrieval_query_count"]

        )

    return fused, query_reports


# ============================================================
# CROSS-ENCODER RERANKING
# ============================================================

def rerank_candidates(
    original_query,
    fused_candidates,
    kb_lookup,
    cross_encoder
):

    candidates = fused_candidates[:MAX_CANDIDATES]

    pairs = []

    records = []

    excluded = []

    for candidate in candidates:

        chunk_id = candidate["chunk_id"]

        record = kb_lookup.get(chunk_id)

        if record is None:

            excluded.append({

                "chunk_id": chunk_id,

                "reason": "NOT_FOUND_IN_KB"

            })

            continue

        text = record.get("text", "")

        if not text.strip():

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

        # IMPORTANT:
        # Use the ORIGINAL user question for final relevance ranking.

        pairs.append([

            original_query,

            text

        ])

        merged = dict(candidate)

        merged.update({

            "text": text,

            "chunk_type": record.get("chunk_type"),

            "source_document": record.get(
                "source_document"
            ),

            "source_version": record.get(
                "source_version"
            ),

            "source_pages": record.get(
                "source_pages"
            ),

            "parent_chunk_id": record.get(
                "parent_chunk_id"
            ),

            "candidate_type": classify_candidate(record)

        })

        records.append(merged)

    if not pairs:

        raise RuntimeError(
            "No eligible candidates available for reranking."
        )

    print("\nCrossEncoder reranking...")

    print("Candidates:", len(pairs))

    scores = cross_encoder.predict(

        pairs,

        batch_size=BATCH_SIZE,

        show_progress_bar=False

    )

    for record, score in zip(records, scores):

        record["cross_encoder_score"] = float(score)

    reranked = sorted(

        records,

        key=lambda x: (

            -x["cross_encoder_score"],

            x["fusion_rank"],

            x["chunk_id"]

        )

    )

    for rank, record in enumerate(
        reranked,
        start=1
    ):

        record["rerank_rank"] = rank

    return (

        reranked[:RERANK_TOP_K],

        reranked,

        excluded

    )


# ============================================================
# EVIDENCE SELECTION
# ============================================================

def select_evidence(reranked):

    """
    Select evidence while limiting GeneralQA dominance.

    This is a diversity constraint, not a claim that every
    selected primary source is legally relevant.
    """

    selected = []

    generalqa_count = 0

    skipped = []

    for record in reranked:

        if len(selected) >= EVIDENCE_TOP_K:
            break

        is_generalqa = (
            record["candidate_type"]
            == "SUPPORTING_GUIDANCE_CANDIDATE"
        )

        if (
            is_generalqa
            and generalqa_count >= MAX_GENERALQA_EVIDENCE
        ):

            skipped.append({

                "chunk_id": record["chunk_id"],

                "reason": "GENERALQA_SELECTION_LIMIT"

            })

            continue

        selected.append(record)

        if is_generalqa:

            generalqa_count += 1

    evidence = []

    for rank, record in enumerate(
        selected,
        start=1
    ):

        evidence.append({

            "evidence_rank": rank,

            "chunk_id": record["chunk_id"],

            "candidate_type": record["candidate_type"],

            "chunk_type": record.get("chunk_type"),

            "source_document": record.get(
                "source_document"
            ),

            "source_version": record.get(
                "source_version"
            ),

            "source_pages": record.get(
                "source_pages"
            ),

            "cross_encoder_score": record[
                "cross_encoder_score"
            ],

            "rrf_score": record["rrf_score"],

            "retrieval_query_count": record[
                "retrieval_query_count"
            ],

            "text": record["text"]

        })

    return evidence, skipped


# ============================================================
# EVIDENCE FORMATTING
# ============================================================

def format_evidence(evidence):

    blocks = []

    for item in evidence:

        blocks.append(

            f"""
[EVIDENCE_ID: {item["chunk_id"]}]
[SOURCE_TYPE: {item["candidate_type"]}]
[CHUNK_TYPE: {item.get("chunk_type")}]
[SOURCE_DOCUMENT: {item.get("source_document")}]
[SOURCE_VERSION: {item.get("source_version")}]

{item["text"]}

[END_EVIDENCE]
"""

        )

    return "\n".join(blocks)


# ============================================================
# PROMPTS
# ============================================================

SYSTEM_PROMPT = """
You are a careful Indian consumer-law information assistant.

Answer the user's consumer complaint question using ONLY
the evidence supplied in the prompt.

STRICT RULES:

1. Do not rely on outside legal knowledge.
2. Do not invent statutory provisions or legal requirements.
3. Treat statutory text as the primary legal authority.
4. GeneralQA records are supporting guidance candidates,
   not automatically authoritative legal sources.
5. Do not treat a retrieval score as proof that a source
   legally applies to the user's facts.
6. Do not guarantee a refund, repair, replacement,
   compensation or legal outcome.
7. Distinguish established legal provisions from
   practical suggestions.
8. If important information is missing, identify it.
9. If the supplied evidence does not establish a point,
   clearly say that the available sources do not establish it.
10. Do not invent warranty deadlines, notice periods,
    procedures or regulatory requirements.
11. Use clear, simple English.
12. Cite legal statements immediately using the exact
    supplied evidence IDs.
13. A defect in goods and a product-liability action
    are not automatically the same legal issue.
14. Do not claim that statutory product-liability compensation
    is available unless the supplied evidence supports
    the required harm and other statutory conditions.
15. Do not treat a company's failure to answer calls alone
    as proof of a legal violation.
16. Distinguish manufacturer, seller and service-provider
    responsibilities.
17. Do not confuse Section 2(47) with Section 82.
18. Do not describe an e-commerce rule as applicable unless
    the facts establish an e-commerce transaction.

CITATION FORMAT:

[CPA_2019_S002_D010_C01]

Only cite IDs supplied in the evidence.

Never invent citation IDs.

Do not cite a source unless it supports the statement.

Never append an invented child suffix to a supplied ID.

Do not claim that a GeneralQA record is a statutory provision.

If evidence is insufficient for part of the question,
explain the limitation instead of guessing.

The answer should be practical, structured and
understandable to an ordinary consumer.
"""


def build_user_prompt(query, evidence_text):

    return f"""
CONSUMER QUESTION:

{query}

TASK:

Provide a grounded response to this consumer.

Address the following where supported by the evidence:

1. What legal issue may arise from the defective TV?
2. What consumer-law provisions may be relevant?
3. What practical steps can the consumer take now?
4. What documents and evidence should be preserved?
5. What remedies may be available under the supplied law?
6. What facts are still needed to assess the situation?

IMPORTANT FACTS:

- The TV was purchased last year.
- Its display is not working properly.
- Its warranty is expected to expire next month.
- The company is reportedly not returning calls.

DO NOT ASSUME:

- That the company has formally rejected a warranty claim.
- The exact cause of the display defect.
- That the defect existed at delivery.
- That the manufacturer is automatically liable.
- That product-liability compensation is automatically available.
- That an e-commerce transaction took place.
- That the warranty will automatically be extended.

RESPONSE GUIDANCE:

- Give appropriate importance to the statutory definition
  of defect and deficiency where supplied.
- Explain the relevance of Section 39 only within
  its statutory conditions.
- Distinguish the available legal grounds from
  the remedies a Commission may order.
- Do not invent a warranty-extension rule.
- Do not invent a compulsory notice procedure.
- Do not invent a filing procedure absent from the evidence.
- Distinguish practical evidence-preservation suggestions
  from statutory requirements.

SUPPLIED LEGAL EVIDENCE:

{evidence_text}

Write the answer using only the supplied evidence.
"""


# ============================================================
# OLLAMA
# ============================================================

def call_ollama(query, evidence):

    evidence_text = format_evidence(evidence)

    user_prompt = build_user_prompt(
        query,
        evidence_text
    )

    payload = {

        "model": LLM_MODEL,

        "stream": False,

        "think": False,

        "messages": [

            {

                "role": "system",

                "content": SYSTEM_PROMPT

            },

            {

                "role": "user",

                "content": user_prompt

            }

        ],

        "options": {

            "temperature": TEMPERATURE,

            "num_ctx": NUM_CTX,

            "num_predict": NUM_PREDICT

        }

    }

    request = urllib.request.Request(

        OLLAMA_URL,

        data=json.dumps(payload).encode("utf-8"),

        headers={

            "Content-Type": "application/json"

        },

        method="POST"

    )

    print("\nGenerating grounded answer...")

    start = time.time()

    try:

        with urllib.request.urlopen(

            request,

            timeout=900

        ) as response:

            result = json.loads(

                response.read().decode("utf-8")

            )

    except urllib.error.URLError as error:

        raise RuntimeError(

            f"Ollama connection failed: {error}. "
            "Check that Ollama is running."

        )

    elapsed = time.time() - start

    message = result.get("message", {})

    answer = message.get("content", "")

    if not answer.strip():

        raise RuntimeError(
            "Ollama returned empty answer content."
        )

    tokens = result.get("eval_count", 0)

    speed = (

        tokens / elapsed

        if elapsed > 0 and tokens

        else None

    )

    return {

        "answer": answer.strip(),

        "elapsed_seconds": round(elapsed, 2),

        "output_tokens": tokens,

        "tokens_per_second": (

            round(speed, 2)

            if speed

            else None

        ),

        "model": LLM_MODEL

    }


# ============================================================
# CITATION AUDIT
# ============================================================

def extract_citations(answer):

    return re.findall(

        r"\[([A-Z0-9_]+)\]",

        answer

    )


def audit_citations(answer, evidence):

    supplied_ids = {

        item["chunk_id"]

        for item in evidence

    }

    citations = extract_citations(answer)

    cited_ids = set(citations)

    invalid = sorted(

        cited_ids - supplied_ids

    )

    unused = sorted(

        supplied_ids - cited_ids

    )

    return {

        "citation_count": len(citations),

        "unique_citation_count": len(cited_ids),

        "all_citations_valid": (

            len(invalid) == 0

        ),

        "invalid_citations": invalid,

        "unused_supplied_evidence_ids": unused,

        "all_supplied_evidence_cited": (

            len(unused) == 0

        ),

        "citation_validity_note": (

            "Valid IDs do not prove that citations "
            "support the associated legal statements."

        )

    }


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)

    print("RETRIEVAL-TO-GENERATION V2")

    print("=" * 75)

    print("\nORIGINAL QUESTION:")

    print(QUERY)

    OUTPUT_DIR.mkdir(

        parents=True,

        exist_ok=True

    )

    # --------------------------------------------------------
    # LOAD KNOWLEDGE BASE
    # --------------------------------------------------------

    print("\n[1] Loading knowledge base...")

    kb_lookup = load_knowledge_base()

    print("Eligible KB records:", len(kb_lookup))

    # --------------------------------------------------------
    # LOAD FAISS
    # --------------------------------------------------------

    print("\n[2] Loading FAISS index...")

    faiss_index = faiss.read_index(

        str(FAISS_INDEX_PATH)

    )

    mapping_data = load_json(

        FAISS_MAPPING_PATH

    )

    mapping_records = extract_mapping_records(

        mapping_data

    )

    mapping = [

        item["chunk_id"]

        for item in mapping_records

    ]

    if faiss_index.ntotal != len(mapping):

        raise ValueError(

            f"FAISS vectors: {faiss_index.ntotal}; "
            f"mapping records: {len(mapping)}"

        )

    if faiss_index.d != 384:

        raise ValueError(

            f"Unexpected FAISS dimension: {faiss_index.d}"

        )

    for chunk_id in mapping:

        if chunk_id not in kb_lookup:

            raise ValueError(

                f"FAISS mapping ID missing from KB: {chunk_id}"

            )

    print("FAISS vectors:", faiss_index.ntotal)

    print("FAISS dimension:", faiss_index.d)

    print("FAISS mapping integrity: PASS")

    # --------------------------------------------------------
    # BUILD BM25
    # --------------------------------------------------------

    print("\n[3] Building BM25 corpus...")

    corpus_ids = mapping

    tokenized_corpus = [

        tokenize(

            kb_lookup[chunk_id]["text"]

        )

        for chunk_id in corpus_ids

    ]

    bm25 = BM25Okapi(

        tokenized_corpus

    )

    print("BM25 documents:", len(tokenized_corpus))

    # --------------------------------------------------------
    # LOAD EMBEDDING MODEL
    # --------------------------------------------------------

    print("\n[4] Loading embedding model...")

    embedding_model = SentenceTransformer(

        EMBEDDING_MODEL,

        device="cpu"

    )

    embedding_model.max_seq_length = (

        EMBEDDING_MAX_LENGTH

    )

    print("Embedding model loaded.")

    print(

        "Maximum sequence length:",

        embedding_model.max_seq_length

    )

    # --------------------------------------------------------
    # MULTI-QUERY RETRIEVAL
    # --------------------------------------------------------

    print("\n[5] MULTI-QUERY HYBRID RETRIEVAL")

    fused, query_reports = retrieve_candidates(

        EXPANDED_QUERIES,

        embedding_model,

        faiss_index,

        mapping,

        bm25,

        corpus_ids

    )

    print("\nTotal unique fused candidates:", len(fused))

    # --------------------------------------------------------
    # LOAD CROSS ENCODER
    # --------------------------------------------------------

    print("\n[6] Loading CrossEncoder...")

    cross_encoder = CrossEncoder(

        CROSS_ENCODER_MODEL,

        max_length=CROSS_ENCODER_MAX_LENGTH,

        device=CROSS_ENCODER_DEVICE

    )

    print("CrossEncoder loaded.")

    # --------------------------------------------------------
    # RERANK
    # --------------------------------------------------------

    print("\n[7] CROSS-ENCODER RERANKING")

    final_results, all_reranked, excluded = (

        rerank_candidates(

            QUERY,

            fused,

            kb_lookup,

            cross_encoder

        )

    )

    print("\nTOP RERANKED RESULTS")

    for item in all_reranked[:20]:

        print(

            item["rerank_rank"],

            item["chunk_id"],

            "Score:",

            round(item["cross_encoder_score"], 4),

            "|",

            item["candidate_type"]

        )

    # --------------------------------------------------------
    # EVIDENCE SELECTION
    # --------------------------------------------------------

    print("\n[8] EVIDENCE SELECTION")

    evidence, selection_skipped = select_evidence(

        final_results

    )

    evidence_ids = [

        item["chunk_id"]

        for item in evidence

    ]

    print("Selected evidence:", len(evidence))

    for item in evidence:

        print(

            item["evidence_rank"],

            item["chunk_id"],

            item["candidate_type"]

        )

    primary_count = sum(

        item["candidate_type"] == "PRIMARY_LEGAL_SOURCE"

        for item in evidence

    )

    generalqa_count = sum(

        item["candidate_type"]
        == "SUPPORTING_GUIDANCE_CANDIDATE"

        for item in evidence

    )

    print("Primary legal sources:", primary_count)

    print("GeneralQA sources:", generalqa_count)

    if primary_count == 0:

        raise RuntimeError(

            "No primary legal source was selected. "
            "Generation stopped."

        )

    # --------------------------------------------------------
    # GENERATION
    # --------------------------------------------------------

    print("\n[9] GROUNDED GENERATION")

    generation = call_ollama(

        QUERY,

        evidence

    )

    answer = generation["answer"]

    # --------------------------------------------------------
    # CITATION AUDIT
    # --------------------------------------------------------

    print("\n[10] CITATION VALIDATION")

    citation_audit = audit_citations(

        answer,

        evidence

    )

    print(

        "Citation count:",

        citation_audit["citation_count"]

    )

    print(

        "Unique citations:",

        citation_audit["unique_citation_count"]

    )

    print(

        "All citation IDs valid:",

        citation_audit["all_citations_valid"]

    )

    print(

        "Invalid citations:",

        citation_audit["invalid_citations"]

    )

    # --------------------------------------------------------
    # SAVE RESULT
    # --------------------------------------------------------

    result = {

        "version": "RETRIEVAL_TO_GENERATION_V2",

        "created_at": datetime.now().isoformat(

            timespec="seconds"

        ),

        "query": QUERY,

        "expanded_queries": query_reports,

        "configuration": {

            "embedding_model": EMBEDDING_MODEL,

            "embedding_max_length": EMBEDDING_MAX_LENGTH,

            "cross_encoder_model": CROSS_ENCODER_MODEL,

            "cross_encoder_max_length": (
                CROSS_ENCODER_MAX_LENGTH
            ),

            "llm_model": LLM_MODEL,

            "faiss_top_k_per_query": (
                FAISS_TOP_K_PER_QUERY
            ),

            "bm25_top_k_per_query": (
                BM25_TOP_K_PER_QUERY
            ),

            "rrf_k": RRF_K,

            "max_candidates": MAX_CANDIDATES,

            "rerank_top_k": RERANK_TOP_K,

            "evidence_top_k": EVIDENCE_TOP_K,

            "max_generalqa_evidence": (
                MAX_GENERALQA_EVIDENCE
            ),

            "query_weights": QUERY_WEIGHTS

        },

        "retrieval": {

            "fused_candidate_count": len(fused),

            "fused_candidates": fused,

            "reranked_results": final_results,

            "all_reranked_candidates": all_reranked,

            "excluded_candidates": excluded,

            "evaluation_status": (
                "PRELIMINARY_NOT_HUMAN_VERIFIED"
            )

        },

        "evidence_selection": {

            "selected_evidence_ids": evidence_ids,

            "primary_legal_source_count": primary_count,

            "generalqa_source_count": generalqa_count,

            "selection_skipped": selection_skipped,

            "evidence": evidence

        },

        "generation": generation,

        "answer": answer,

        "citation_audit": citation_audit,

        "limitations": [

            "Retrieval relevance has not been human verified.",

            "Query expansion is deterministic and manually specified.",

            "CrossEncoder scores are not calibrated probabilities.",

            "Evidence diversity constraints do not prove legal relevance.",

            "Citation ID validity does not prove legal accuracy.",

            "The knowledge base may not contain every relevant legal source.",

            "The generated answer requires independent content review.",

            "This experiment does not establish production readiness."

        ],

        "original_kb_modified": False,

        "original_faiss_index_modified": False

    }

    save_json(

        OUTPUT_FILE,

        result

    )

    # --------------------------------------------------------
    # TERMINAL REPORT
    # --------------------------------------------------------

    print("\n" + "=" * 75)

    print("GENERATED ANSWER")

    print("=" * 75)

    print(answer)

    print("\n" + "=" * 75)

    print("FINAL REPORT")

    print("=" * 75)

    print("Original query:", QUERY)

    print("Expanded queries:", len(EXPANDED_QUERIES))

    print("Fused candidates:", len(fused))

    print("Reranked candidates:", len(all_reranked))

    print("Selected evidence:", len(evidence))

    print("Primary legal sources:", primary_count)

    print("GeneralQA sources:", generalqa_count)

    print(

        "Generation time:",

        generation["elapsed_seconds"]

    )

    print(

        "Output tokens:",

        generation["output_tokens"]

    )

    print(

        "Citation IDs valid:",

        citation_audit["all_citations_valid"]

    )

    print("\nSaved result:")

    print(OUTPUT_FILE)

    print("\nOriginal KB unchanged.")

    print("Original FAISS index unchanged.")

    print("=" * 75)


if __name__ == "__main__":

    main()