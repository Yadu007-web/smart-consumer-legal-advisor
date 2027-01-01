"""
INTERACTIVE RETRIEVAL-TO-GENERATION TEST FRAMEWORK
==================================================

Purpose:
    Test different Indian consumer complaints using one reusable script.

Features:
    1. Enter a new complaint every time the script runs.
    2. Optionally provide additional retrieval queries.
    3. Reuse the existing V2 retrieval and reranking pipeline.
    4. Use scenario-neutral evidence selection.
    5. Generate answers using the local Ollama model.
    6. Validate evidence IDs in generated legal claims.
    7. Save a separate JSON report for every test.

Important:
    - Does not modify V2.
    - Does not modify V9 Modified.
    - Does not modify the knowledge base.
    - Does not modify the FAISS index.
    - Citation validation is structural, not legal verification.
"""

import json
import sys
import time
import traceback
import re

from pathlib import Path
from datetime import datetime

import requests
import numpy as np
import faiss

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

import test_retrieval_to_generation_v2 as base


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

# ------------------------------------------------------------
# Retrieval configuration
# ------------------------------------------------------------

FAISS_TOP_K_PER_QUERY = 30
BM25_TOP_K_PER_QUERY = 30

RRF_K = 60

MAX_CANDIDATES = 100
RERANK_TOP_K = 20
BATCH_SIZE = 16

# ------------------------------------------------------------
# Evidence selection configuration
# ------------------------------------------------------------

EVIDENCE_TOP_K = 8

# Maximum number of GeneralQA records.
MAX_GENERALQA_EVIDENCE = 2

# Prefer statutory/legal sources.
REQUIRE_PRIMARY_EVIDENCE = True

# ------------------------------------------------------------
# Embedding configuration
# ------------------------------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MAX_LENGTH = 256

# ------------------------------------------------------------
# Cross-encoder configuration
# ------------------------------------------------------------

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CROSS_ENCODER_DEVICE = "cpu"
CROSS_ENCODER_MAX_LENGTH = 512

# ------------------------------------------------------------
# Ollama configuration
# ------------------------------------------------------------

LLM_MODEL = "qwen3.5:4b"

OLLAMA_URL = "http://localhost:11434/api/chat"

TEMPERATURE = 0
NUM_CTX = 8192
NUM_PREDICT = 2500
OLLAMA_TIMEOUT = 900

# ------------------------------------------------------------
# Knowledge base paths
# ------------------------------------------------------------

KB_PATH = (
    ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "integrated"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)

FAISS_INDEX_PATH = (
    ROOT
    / "data"
    / "knowledge_base"
    / "vector_store"
    / "faiss_v1"
    / "legal_knowledge_base.index"
)

FAISS_MAPPING_PATH = (
    ROOT
    / "data"
    / "knowledge_base"
    / "vector_store"
    / "faiss_v1"
    / "faiss_row_mapping.json"
)

# ------------------------------------------------------------
# Output configuration
# ------------------------------------------------------------

OUTPUT_DIR = (
    ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "retrieval_to_generation_interactive"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_FULL_RERANKED_POOL = True


# ============================================================
# 2. GENERIC SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are an Indian consumer-law information assistant.

Your task is to help consumers understand their possible rights
and practical next steps using ONLY the supplied evidence.

IMPORTANT RULES:

1. Use only the supplied evidence.
2. Do not invent legal sections, rules, deadlines, procedures,
   authorities, or legal remedies.
3. Do not assume that a particular law applies unless the facts
   and supplied evidence support that conclusion.
4. Distinguish between statutory provisions and general guidance.
5. GeneralQA records are supplementary guidance, not statutory
   authority.
6. Do not present an allegation as an established legal violation.
7. Do not assume that a seller, manufacturer, service centre,
   or e-commerce platform has violated the law without sufficient
   supporting facts.
8. If important information is missing, explicitly identify it.
9. Do not invent evidence IDs.
10. Every legal claim must cite the exact evidence IDs that support it.
11. If the evidence does not establish a legal conclusion, say so.
12. Explain the answer in simple language.
13. Avoid unnecessary legal jargon.
14. Do not provide guarantees about the outcome of a complaint.
15. Do not claim to be a lawyer or provide a definitive legal opinion.

Return ONLY valid JSON.

Use this exact structure:

{
    "practical_steps": [
        "Practical step 1",
        "Practical step 2"
    ],

    "legal_claims": [
        {
            "topic": "Relevant legal topic",
            "text": "Explanation of the legal position",
            "evidence_ids": [
                "EXACT_EVIDENCE_ID"
            ]
        }
    ],

    "missing_information": [
        "Information needed to assess the matter"
    ],

    "limitations": [
        "Any limitation arising from the available evidence"
    ]
}

If no legal claim can be supported, return an empty legal_claims list.

If no additional information is needed, return an empty
missing_information list.

Do not include Markdown formatting outside the JSON.
"""


# ============================================================
# 3. INTERACTIVE QUESTION INPUT
# ============================================================

def get_multiline_input():

    print("\n" + "=" * 75)
    print("ENTER YOUR CONSUMER COMPLAINT")
    print("=" * 75)

    print(
        "\nEnter your complaint below."
        "\nYou can paste multiple lines."
        "\nPress ENTER on an empty line when finished.\n"
    )

    lines = []

    while True:

        try:
            line = input()

        except EOFError:
            break

        if not line.strip():

            if lines:
                break

            continue

        lines.append(line)

    question = "\n".join(lines).strip()

    if not question:
        raise ValueError("No complaint question was entered.")

    return question


def get_expansion_queries(original_question):

    print("\n" + "=" * 75)
    print("ADDITIONAL RETRIEVAL QUERIES")
    print("=" * 75)

    print(
        "\nYou can enter additional search queries to improve retrieval."
        "\nEnter one query per line."
        "\nPress ENTER on an empty line to finish."
        "\n\nIf you do not enter anything, only the original question "
        "will be used.\n"
    )

    queries = [original_question]

    while True:

        query = input("Additional query: ").strip()

        if not query:
            break

        queries.append(query)

    return queries


# ============================================================
# 4. APPLY CONFIGURATION TO V2
# ============================================================

def configure_base():

    """
    Override V2 module variables in memory.

    This does not modify the V2 source file.
    """

    base.EMBEDDING_MODEL = EMBEDDING_MODEL
    base.EMBEDDING_MAX_LENGTH = EMBEDDING_MAX_LENGTH

    base.CROSS_ENCODER_MODEL = CROSS_ENCODER_MODEL
    base.CROSS_ENCODER_DEVICE = CROSS_ENCODER_DEVICE
    base.CROSS_ENCODER_MAX_LENGTH = CROSS_ENCODER_MAX_LENGTH

    base.LLM_MODEL = LLM_MODEL
    base.OLLAMA_URL = OLLAMA_URL
    base.TEMPERATURE = TEMPERATURE
    base.NUM_CTX = NUM_CTX
    base.NUM_PREDICT = NUM_PREDICT

    base.FAISS_TOP_K_PER_QUERY = FAISS_TOP_K_PER_QUERY
    base.BM25_TOP_K_PER_QUERY = BM25_TOP_K_PER_QUERY

    base.RRF_K = RRF_K
    base.MAX_CANDIDATES = MAX_CANDIDATES
    base.RERANK_TOP_K = RERANK_TOP_K
    base.BATCH_SIZE = BATCH_SIZE

    base.KB_PATH = KB_PATH
    base.FAISS_INDEX_PATH = FAISS_INDEX_PATH
    base.FAISS_MAPPING_PATH = FAISS_MAPPING_PATH


# ============================================================
# 5. LOAD KNOWLEDGE BASE
# ============================================================

def load_knowledge_base():

    print("\n[1] Loading knowledge base...")

    with open(KB_PATH, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(
            "Expected knowledge base to contain a list of records."
        )

    if not records:
        raise ValueError("Knowledge base is empty.")

    kb_lookup = {}

    for record in records:

        if not isinstance(record, dict):
            continue

        record_id = record.get("chunk_id")

        if not record_id:
            continue

        kb_lookup[record_id] = record

    print("Knowledge base records:", len(records))
    print("Records in lookup:", len(kb_lookup))

    eligible_count = sum(
        1 for record in records
        if record.get("embedding_eligible") is True
    )

    print("Embedding-eligible records:", eligible_count)

    if len(kb_lookup) != len(records):
        print(
            "WARNING: Some records have missing IDs or duplicate IDs."
        )

    return records, kb_lookup

# ============================================================
# 6. LOAD FAISS AND BM25
# ============================================================

def load_retrieval_components(records):

    print("\n[2] Loading FAISS index and row mapping...")

    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(
            f"Missing FAISS index: {FAISS_INDEX_PATH}"
        )

    if not FAISS_MAPPING_PATH.exists():
        raise FileNotFoundError(
            f"Missing FAISS mapping: {FAISS_MAPPING_PATH}"
        )

    # Load FAISS index
    faiss_index = faiss.read_index(str(FAISS_INDEX_PATH))

    # Load mapping JSON
    mapping_data = base.load_json(FAISS_MAPPING_PATH)

    # Extract mapping records using the existing V2 function
    mapping_records = base.extract_mapping_records(mapping_data)

    # Sort by FAISS row and extract string chunk IDs
    mapping = [
        item["chunk_id"]
        for item in sorted(
            mapping_records,
            key=lambda item: item["row"]
        )
    ]

    print("FAISS vectors:", faiss_index.ntotal)
    print("FAISS dimension:", faiss_index.d)
    print("FAISS mapping records:", len(mapping_records))
    print("FAISS chunk IDs:", len(mapping))

    if faiss_index.ntotal != len(mapping):
        raise ValueError(
            "FAISS index size does not match mapping size."
        )

    if len(set(mapping)) != len(mapping):
        raise ValueError(
            "Duplicate chunk IDs detected in FAISS mapping."
        )

    print("First mapped chunk:", mapping[0])
    print("Last mapped chunk:", mapping[-1])

    # Prepare BM25
    print("\n[3] Preparing BM25...")

    corpus = []
    corpus_ids = []

    for record in records:

        record_id = record.get("chunk_id")
        text = record.get("text", "")

        if not record_id or not text:
            continue

        corpus.append(base.tokenize(text))
        corpus_ids.append(record_id)

    bm25 = BM25Okapi(corpus)

    print("BM25 records:", len(corpus))

    return faiss_index, mapping, bm25, corpus_ids
# ============================================================
# 7. LOAD MODELS
# ============================================================

def load_models():

    print("\n[4] Loading embedding model...")

    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    embedding_model.max_seq_length = EMBEDDING_MAX_LENGTH

    print("Embedding model loaded.")

    print("\n[5] Loading cross-encoder...")

    cross_encoder = CrossEncoder(
        CROSS_ENCODER_MODEL,
        device=CROSS_ENCODER_DEVICE,
        max_length=CROSS_ENCODER_MAX_LENGTH
    )

    print("Cross-encoder loaded.")

    return embedding_model, cross_encoder


# ============================================================
# 8. RETRIEVAL
# ============================================================

def run_retrieval(
    queries,
    embedding_model,
    faiss_index,
    mapping,
    bm25,
    corpus_ids
):

    print("\n[6] Running multi-query hybrid retrieval...")

    # Original question receives a higher weight.
    weights = [2.0] + [1.0] * (len(queries) - 1)

    base.QUERY = queries[0]
    base.EXPANDED_QUERIES = queries
    base.QUERY_WEIGHTS = weights

    start = time.time()

    result = base.retrieve_candidates(
        queries,
        embedding_model,
        faiss_index,
        mapping,
        bm25,
        corpus_ids
    )

    retrieval_time = time.time() - start

    if isinstance(result, tuple):

        fused_candidates = result[0]

        retrieval_details = (
            result[1] if len(result) > 1 else None
        )

    else:

        fused_candidates = result
        retrieval_details = None

    print("Fused candidates:", len(fused_candidates))
    print("Retrieval time:", round(retrieval_time, 2), "seconds")

    return fused_candidates, retrieval_details, retrieval_time


# ============================================================
# 9. RERANKING
# ============================================================

def run_reranking(
    queries,
    fused_candidates,
    kb_lookup,
    cross_encoder
):
    """
    Multi-query cross-encoder reranking.

    Each candidate is scored against every retrieval query.

    Query weights:
        Original question: 2.0
        Additional queries: 1.0 each

    The final ranking uses the weighted mean of the
    query-specific cross-encoder scores.
    """

    print("\n[4] MULTI-QUERY RERANKING")

    start_time = time.time()

    # --------------------------------------------------------
    # Validate query input
    # --------------------------------------------------------

    if isinstance(queries, str):
        raise TypeError(
            "run_reranking() expected a list of queries, "
            "but received a single string. "
            "Pass 'queries', not 'question'."
        )

    if not isinstance(queries, (list, tuple)):
        raise TypeError(
            "Queries must be a list or tuple of strings."
        )

    queries = [
        q.strip()
        for q in queries
        if isinstance(q, str) and q.strip()
    ]

    if not queries:
        raise ValueError(
            "No valid retrieval queries were provided."
        )

    print("\nDEBUG: MULTI-QUERY INPUT")
    print("Queries type:", type(queries))
    print("Queries length:", len(queries))

    for index, query in enumerate(queries, start=1):
        print(f"Q{index}: {query}")

    # --------------------------------------------------------
    # Initial reranking
    # --------------------------------------------------------

    print("\nCrossEncoder reranking...")
    print("Candidates:", len(fused_candidates))

    (
        initial_top,
        full_reranked,
        excluded
    ) = base.rerank_candidates(
        queries[0],
        fused_candidates,
        kb_lookup,
        cross_encoder
    )

    print(
        "Initial reranked candidates:",
        len(full_reranked)
    )

    # --------------------------------------------------------
    # Prepare query weights
    # --------------------------------------------------------

    query_weights = (
        [2.0] +
        [1.0] * (len(queries) - 1)
    )

    total_weight = sum(query_weights)

    # --------------------------------------------------------
    # Prepare candidate-query pairs
    # --------------------------------------------------------

    pairs = []

    candidate_pair_counts = []

    valid_candidates = []

    for record in full_reranked:

        candidate_text = record.get("text", "")

        if not candidate_text:
            continue

        valid_candidates.append(record)

        candidate_pair_counts.append(len(queries))

        for query in queries:

            pairs.append([
                query,
                candidate_text
            ])

    if not pairs:
        raise ValueError(
            "No valid candidate-query pairs available."
        )

    expected_pairs = (
        len(valid_candidates) * len(queries)
    )

    if len(pairs) != expected_pairs:
        raise RuntimeError(
            "Candidate-query pair count mismatch."
        )

    print("\nCalculating query-specific relevance scores...")

    print("Valid candidates:", len(valid_candidates))
    print("Queries per candidate:", len(queries))
    print("Total CrossEncoder pairs:", len(pairs))

    # --------------------------------------------------------
    # CrossEncoder prediction
    # --------------------------------------------------------

    scores = cross_encoder.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True
    )

    if len(scores) != len(pairs):
        raise RuntimeError(
            "CrossEncoder returned an unexpected number of scores."
        )

    # --------------------------------------------------------
    # Calculate weighted multi-query scores
    # --------------------------------------------------------

    score_position = 0

    for record in valid_candidates:

        query_scores = {}

        candidate_scores = []

        for query_index in range(len(queries)):

            score = float(scores[score_position])

            score_position += 1

            query_scores[
                f"query_{query_index + 1}"
            ] = score

            candidate_scores.append(score)

        weighted_score = sum(
            score * weight
            for score, weight in zip(
                candidate_scores,
                query_weights
            )
        ) / total_weight

        record["query_specific_scores"] = query_scores

        record["multi_query_score"] = float(
            weighted_score
        )

    # --------------------------------------------------------
    # Verify score storage
    # --------------------------------------------------------

    expected_score_count = len(queries)

    for record in valid_candidates:

        actual_count = len(
            record["query_specific_scores"]
        )

        if actual_count != expected_score_count:

            raise RuntimeError(
                f"Incorrect score count for "
                f"{record.get('chunk_id')}: "
                f"expected {expected_score_count}, "
                f"received {actual_count}"
            )

    print("\nDEBUG: SCORE VALIDATION")

    print(
        "Expected scores per candidate:",
        expected_score_count
    )

    print(
        "Stored scores per candidate:",
        len(valid_candidates[0]["query_specific_scores"])
    )

    print(
        "First candidate score keys:",
        list(
            valid_candidates[0]["query_specific_scores"].keys()
        )
    )

    # --------------------------------------------------------
    # Final ranking
    # --------------------------------------------------------

    full_reranked = sorted(
        valid_candidates,

        key=lambda record: (
            -record["multi_query_score"],
            -float(record.get("rrf_score", 0.0)),
            record.get("chunk_id", "")
        )
    )

    # Assign final ranks

    for rank, record in enumerate(
        full_reranked,
        start=1
    ):

        record["multi_query_rank"] = rank

    top_reranked = full_reranked[:RERANK_TOP_K]

    reranking_time = time.time() - start_time

    # --------------------------------------------------------
    # Display results
    # --------------------------------------------------------

    print("\nTop reranked candidates:", len(top_reranked))

    print(
        "Full reranked candidates:",
        len(full_reranked)
    )

    print("Excluded candidates:", len(excluded))

    print("\nTOP 20 MULTI-QUERY RERANKED")

    for record in top_reranked:

        print(
            f"{record['multi_query_rank']:02d}. "
            f"{record.get('chunk_id', 'UNKNOWN')} | "
            f"Multi-query score: "
            f"{record['multi_query_score']:.4f} | "
            f"RRF: "
            f"{record.get('rrf_score', 0.0):.5f}"
        )

    return (
        top_reranked,
        full_reranked,
        excluded,
        reranking_time
    )
# ============================================================
# 10. SCENARIO-NEUTRAL EVIDENCE SELECTION
# ============================================================

def get_record_id(record):

    return (
        record.get("chunk_id")
        or record.get("id")
        or record.get("record_id")
    )


def is_generalqa(record):

    text = " ".join(
        str(record.get(key, ""))
        for key in [
            "source_type",
            "document_type",
            "category",
            "source",
            "dataset",
            "record_type"
        ]
    ).lower()

    record_id = str(get_record_id(record) or "").upper()

    return (
        "GENERALQA" in record_id
        or "GENERALQA" in text
    )


def select_evidence(reranked):

    print("\n[8] Selecting evidence...")

    selected = []

    skipped = []

    generalqa_count = 0

    for candidate in reranked:

        record = candidate

        # Some reranking implementations return IDs.
        if isinstance(candidate, str):
            record = None

        if not isinstance(record, dict):
            skipped.append({
                "candidate": str(candidate),
                "reason": "Candidate is not a record dictionary."
            })
            continue

        record_id = get_record_id(record)

        if not record_id:
            skipped.append({
                "candidate": str(record),
                "reason": "Missing evidence ID."
            })
            continue

        if any(get_record_id(x) == record_id for x in selected):
            continue

        generalqa = is_generalqa(record)

        if generalqa:

            if generalqa_count >= MAX_GENERALQA_EVIDENCE:

                skipped.append({
                    "evidence_id": record_id,
                    "reason": "GeneralQA evidence limit reached."
                })

                continue

            generalqa_count += 1

        selected.append(record)

        if len(selected) >= EVIDENCE_TOP_K:
            break

    if REQUIRE_PRIMARY_EVIDENCE:

        has_primary = any(
            not is_generalqa(record)
            for record in selected
        )

        if not has_primary:

            print(
                "WARNING: No primary legal evidence was selected."
            )

    print("Selected evidence:", len(selected))

    print(
        "Primary legal evidence:",
        sum(not is_generalqa(x) for x in selected)
    )

    print(
        "GeneralQA evidence:",
        sum(is_generalqa(x) for x in selected)
    )

    for index, record in enumerate(selected, start=1):

        print(
            f"{index}. {get_record_id(record)}"
        )

    return selected, skipped


# ============================================================
# 11. FORMAT EVIDENCE FOR THE LLM
# ============================================================

def format_evidence(evidence):

    blocks = []

    for index, record in enumerate(evidence, start=1):

        record_id = get_record_id(record)

        text = record.get("text", "")

        metadata = {}

        for key in [
            "source",
            "source_type",
            "document_name",
            "section",
            "rule",
            "title",
            "category"
        ]:

            if key in record:
                metadata[key] = record[key]

        block = f"""
EVIDENCE {index}

EVIDENCE ID:
{record_id}

METADATA:
{json.dumps(metadata, ensure_ascii=False)}

TEXT:
{text}
"""

        blocks.append(block)

    return "\n".join(blocks)


# ============================================================
# 12. GENERATION PROMPT
# ============================================================

def build_user_prompt(question, evidence):

    evidence_text = format_evidence(evidence)

    return f"""
CONSUMER COMPLAINT:

{question}


SUPPLIED LEGAL EVIDENCE:

{evidence_text}


TASK:

Analyse the consumer complaint using only the supplied evidence.

Provide:
1. Practical steps the consumer can take.
2. Relevant legal claims supported by the evidence.
3. Exact evidence IDs for every legal claim.
4. Missing information.
5. Limitations.

Do not invent statutory provisions or legal procedures.

Return only the required JSON structure.
"""


# ============================================================
# 13. CALL OLLAMA
# ============================================================

def call_ollama(question, evidence):

    print("\n[9] Generating answer using Ollama...")

    user_prompt = build_user_prompt(question, evidence)

    payload = {

        "model": LLM_MODEL,

        "stream": False,

        "think": False,

        "format": "json",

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

    start = time.time()

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=OLLAMA_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    generation_time = time.time() - start

    message = result.get("message", {})

    content = message.get("content", "")

    if not content:
        raise ValueError("Ollama returned an empty response.")

    try:

        generated_json = json.loads(content)

    except json.JSONDecodeError:

        raise ValueError(
            "Ollama did not return valid JSON.\n\n"
            + content
        )

    usage = {

        "generation_time_seconds": round(generation_time, 2),

        "prompt_eval_count": result.get("prompt_eval_count"),

        "eval_count": result.get("eval_count"),

        "tokens_per_second": None

    }

    eval_count = result.get("eval_count")

    if eval_count and generation_time > 0:

        usage["tokens_per_second"] = round(
            eval_count / generation_time,
            2
        )

    print(
        "Generation time:",
        usage["generation_time_seconds"],
        "seconds"
    )

    print("Generated tokens:", eval_count)

    print(
        "Tokens per second:",
        usage["tokens_per_second"]
    )

    return generated_json, usage


# ============================================================
# 14. NORMALIZE GENERATED JSON
# ============================================================

def normalize_list(value):

    if value is None:
        return []

    if isinstance(value, list):
        return value

    return [value]


def normalize_generation(data):

    if not isinstance(data, dict):

        raise ValueError(
            "Generated answer is not a JSON object."
        )

    practical_steps = normalize_list(
        data.get("practical_steps")
    )

    legal_claims = normalize_list(
        data.get("legal_claims")
    )

    missing_information = normalize_list(
        data.get("missing_information")
    )

    limitations = normalize_list(
        data.get("limitations")
    )

    normalized_claims = []

    for claim in legal_claims:

        if isinstance(claim, str):

            normalized_claims.append({

                "topic": "Unspecified",

                "text": claim,

                "evidence_ids": []

            })

        elif isinstance(claim, dict):

            normalized_claims.append({

                "topic": claim.get("topic", "Unspecified"),

                "text": claim.get("text", ""),

                "evidence_ids": normalize_list(
                    claim.get("evidence_ids")
                )

            })

    return {

        "practical_steps": practical_steps,

        "legal_claims": normalized_claims,

        "missing_information": missing_information,

        "limitations": limitations

    }


# ============================================================
# 15. CITATION AUDIT
# ============================================================

def audit_citations(generated, evidence):

    valid_ids = {
        get_record_id(record)
        for record in evidence
        if get_record_id(record)
    }

    cited_ids = []

    invalid_ids = []

    claims_without_citations = []

    for index, claim in enumerate(
        generated["legal_claims"],
        start=1
    ):

        evidence_ids = claim.get("evidence_ids", [])

        if not evidence_ids:

            claims_without_citations.append(index)

        for evidence_id in evidence_ids:

            if not isinstance(evidence_id, str):
                invalid_ids.append(str(evidence_id))
                continue

            if evidence_id in valid_ids:

                cited_ids.append(evidence_id)

            else:

                invalid_ids.append(evidence_id)

    unique_cited = sorted(set(cited_ids))

    structural_pass = (
        len(invalid_ids) == 0
        and len(claims_without_citations) == 0
    )

    return {

        "valid_evidence_ids": sorted(valid_ids),

        "cited_evidence_ids": unique_cited,

        "invalid_evidence_ids": invalid_ids,

        "claims_without_citations": claims_without_citations,

        "citation_id_structural_pass": structural_pass,

        "semantic_support_verified": False

    }


# ============================================================
# 16. RENDER ANSWER
# ============================================================

def display_answer(generated):

    print("\n" + "=" * 75)
    print("GENERATED CONSUMER GUIDANCE")
    print("=" * 75)

    print("\nPRACTICAL STEPS")

    for index, step in enumerate(
        generated["practical_steps"],
        start=1
    ):

        print(f"{index}. {step}")

    print("\nLEGAL CLAIMS")

    for index, claim in enumerate(
        generated["legal_claims"],
        start=1
    ):

        print(f"\n{index}. {claim.get('topic')}")

        print(claim.get("text"))

        print(
            "Evidence IDs:",
            claim.get("evidence_ids", [])
        )

    print("\nMISSING INFORMATION")

    for item in generated["missing_information"]:

        print("-", item)

    print("\nLIMITATIONS")

    for item in generated["limitations"]:

        print("-", item)


# ============================================================
# 17. SAVE TEST REPORT
# ============================================================

def save_report(report):

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    output_path = (
        OUTPUT_DIR
        / f"interactive_test_{timestamp}.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nReport saved:")
    print(output_path)

    return output_path


# ============================================================
# 18. MAIN
# ============================================================

def main():

    print("\n" + "=" * 75)
    print("INTERACTIVE RETRIEVAL-TO-GENERATION TEST")
    print("=" * 75)

    print("Model:", LLM_MODEL)
    print("Embedding:", EMBEDDING_MODEL)
    print("Cross-encoder:", CROSS_ENCODER_MODEL)

    print("=" * 75)

    # --------------------------------------------------------
    # User input
    # --------------------------------------------------------

    question = get_multiline_input()

    queries = get_expansion_queries(question)

    print("\n" + "=" * 75)
    print("TEST CONFIGURATION")
    print("=" * 75)

    print("Original question:")
    print(question)

    print("\nRetrieval queries:")

    for index, query in enumerate(queries, start=1):
        print(f"{index}. {query}")

    configure_base()

    total_start = time.time()

    # --------------------------------------------------------
    # Load knowledge base
    # --------------------------------------------------------

    records, kb_lookup = load_knowledge_base()

    # --------------------------------------------------------
    # Load retrieval components
    # --------------------------------------------------------

    (
        faiss_index,
        mapping,
        bm25,
        corpus_ids
    ) = load_retrieval_components(records)

    # --------------------------------------------------------
    # Load models
    # --------------------------------------------------------

    embedding_model, cross_encoder = load_models()

    # --------------------------------------------------------
    # Retrieval
    # --------------------------------------------------------

    (
        fused_candidates,
        retrieval_details,
        retrieval_time
    ) = run_retrieval(
        queries,
        embedding_model,
        faiss_index,
        mapping,
        bm25,
        corpus_ids
    )

    # --------------------------------------------------------
    # Reranking
    # --------------------------------------------------------

    (
        top_reranked,
        full_reranked,
        excluded_candidates,
        reranking_time
    ) = run_reranking(
        queries,
        fused_candidates,
        kb_lookup,
        cross_encoder
    )

    # --------------------------------------------------------
    # Evidence selection
    # --------------------------------------------------------

    evidence, skipped_candidates = select_evidence(
        top_reranked
    )

    if not evidence:

        raise ValueError(
            "No evidence was selected. Generation stopped."
        )

    # --------------------------------------------------------
    # Generation
    # --------------------------------------------------------

    generated_raw, generation_usage = call_ollama(
        question,
        evidence
    )

    generated = normalize_generation(
        generated_raw
    )

    # --------------------------------------------------------
    # Citation audit
    # --------------------------------------------------------

    audit = audit_citations(
        generated,
        evidence
    )

    total_time = time.time() - total_start

    # --------------------------------------------------------
    # Build report
    # --------------------------------------------------------

    report = {

        "version": "INTERACTIVE_V1.1",

        "timestamp": datetime.now().isoformat(),

        "model": LLM_MODEL,

        "original_question": question,

        "retrieval_queries": queries,

        "configuration": {

            "faiss_top_k_per_query": FAISS_TOP_K_PER_QUERY,

            "bm25_top_k_per_query": BM25_TOP_K_PER_QUERY,

            "rrf_k": RRF_K,

            "max_candidates": MAX_CANDIDATES,

            "rerank_top_k": RERANK_TOP_K,

            "evidence_top_k": EVIDENCE_TOP_K,

            "max_generalqa_evidence": MAX_GENERALQA_EVIDENCE,

            "embedding_model": EMBEDDING_MODEL,

            "cross_encoder_model": CROSS_ENCODER_MODEL,

            "llm_model": LLM_MODEL

        },

        "performance": {

            "knowledge_base_records": len(records),

            "fused_candidates": len(fused_candidates),

            "top_reranked_candidates": len(top_reranked),

            "full_reranked_candidates": len(full_reranked),

            "excluded_candidates": len(excluded_candidates),

            "selected_evidence": len(evidence),

            "primary_legal_evidence": sum(
                not is_generalqa(x) for x in evidence
            ),

            "generalqa_evidence": sum(
                is_generalqa(x) for x in evidence
            ),

            "retrieval_time_seconds": round(
                retrieval_time, 2
            ),

            "reranking_time_seconds": round(
                reranking_time, 2
            ),

            "generation": generation_usage,

            "total_time_seconds": round(
                total_time, 2
            )

        },

        "retrieval_details": retrieval_details,

        "top_reranked_candidates": top_reranked,

        "full_reranked_candidates": (
            full_reranked if SAVE_FULL_RERANKED_POOL else []
        ),

        "excluded_candidates": excluded_candidates,

        "selected_evidence": evidence,

        "skipped_candidates": skipped_candidates,

        "generated_answer": generated,

        "citation_audit": audit,

        "limitations": [

            "Citation ID validation does not establish semantic support.",

            "Legal accuracy requires manual source-to-claim review.",

            "Retrieval rankings do not establish legal applicability.",

            "The generated response is informational and is not a legal opinion."

        ]

    }

    # --------------------------------------------------------
    # Display answer
    # --------------------------------------------------------

    display_answer(generated)

    # --------------------------------------------------------
    # Display citation audit
    # --------------------------------------------------------

    print("\n" + "=" * 75)
    print("CITATION AUDIT")
    print("=" * 75)

    print(
        "Citation ID structural pass:",
        audit["citation_id_structural_pass"]
    )

    print(
        "Invalid evidence IDs:",
        audit["invalid_evidence_ids"]
    )

    print(
        "Claims without citations:",
        audit["claims_without_citations"]
    )

    print(
        "Semantic support verified:",
        audit["semantic_support_verified"]
    )

    # --------------------------------------------------------
    # Save report
    # --------------------------------------------------------

    save_report(report)

    print("\n" + "=" * 75)
    print("TEST COMPLETED")
    print("=" * 75)
# ============================================================
# 19. ENTRY POINT
# ============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nTest interrupted by user.")

    except Exception as error:

        print("\n" + "=" * 75)
        print("TEST FAILED")
        print("=" * 75)

        print(type(error).__name__)
        print(str(error))

        print("\nFull traceback:")

        traceback.print_exc()

        sys.exit(1)