"""
CORRECTED INTERACTIVE RETRIEVAL-TO-GENERATION PIPELINE
======================================================

- Uses the existing knowledge base and FAISS index.
- Leaves V2 and V9 scripts unchanged.
- Performs exactly one CrossEncoder pass over candidate/query pairs.
- Uses weighted multi-query reranking.
- Applies conservative applicability filters to conditional sources.
- Selects primary legal sources before supplementary GeneralQA.
- Produces structured JSON and a structural citation audit.

Important:
This is an evaluation script. Citation-ID validity does not prove
that a citation semantically supports a legal claim. Manual legal
review remains necessary.
"""

import json
import re
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime

import requests
import faiss
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

import test_retrieval_to_generation_v2 as base


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

KB_PATH = (
    ROOT / "data" / "knowledge_base" / "chunks" / "integrated"
    / "all_legal_chunks_with_generalqa_embedding_v3.json"
)
FAISS_INDEX_PATH = (
    ROOT / "data" / "knowledge_base" / "vector_store" / "faiss_v1"
    / "legal_knowledge_base.index"
)
FAISS_MAPPING_PATH = (
    ROOT / "data" / "knowledge_base" / "vector_store" / "faiss_v1"
    / "faiss_row_mapping.json"
)
OUTPUT_DIR = (
    ROOT / "data" / "knowledge_base" / "evaluation"
    / "retrieval_to_generation_interactive"
)

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MAX_LENGTH = 256

CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
CROSS_ENCODER_DEVICE = "cpu"
CROSS_ENCODER_MAX_LENGTH = 512

LLM_MODEL = "qwen3.5:4b"
OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TIMEOUT = 900
TEMPERATURE = 0
NUM_CTX = 8192
NUM_PREDICT = 2500

FAISS_TOP_K_PER_QUERY = 30
BM25_TOP_K_PER_QUERY = 30
RRF_K = 60
MAX_CANDIDATES = 100
RERANK_TOP_K = 30
BATCH_SIZE = 16

EVIDENCE_TOP_K = 8
MAX_GENERALQA_EVIDENCE = 1
ORIGINAL_QUERY_WEIGHT = 2.0
EXPANSION_QUERY_WEIGHT = 1.0

SAVE_FULL_RERANKED_POOL = True
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. PROMPTS
# ============================================================

SYSTEM_PROMPT = """
You are a careful Indian consumer-law information assistant.

Use ONLY the supplied evidence. Do not use outside legal knowledge.

MANDATORY RULES:
1. Do not invent statutory sections, rules, deadlines, procedures,
   authorities, remedies, or legal requirements.
2. Treat statutory text as primary legal authority.
3. GeneralQA is supplementary guidance, not statutory authority.
4. A retrieval score does not prove legal applicability.
5. Do not present an allegation as an established legal violation.
6. Distinguish the responsibilities of manufacturer, seller,
   service provider, and e-commerce entity.
7. Do not assume an online transaction unless the complaint says so.
8. Do not treat product failure alone as product-liability harm.
9. Do not imply that a consumer must obtain laboratory testing in
   every defect complaint. State a testing requirement only if the
   supplied provision makes it relevant to the particular remedy.
10. Do not guarantee repair, replacement, refund, compensation,
    warranty extension, or a legal outcome.
11. Distinguish statutory remedies from practical suggestions.
12. If the evidence does not establish a point, say so clearly.
13. Do not cite a GeneralQA record as if it were a statutory section.
14. Every legal claim must cite one or more exact supplied evidence IDs.
15. Do not invent or alter evidence IDs.
16. Use plain, practical English.
17. Identify only legal issues that arise from the facts actually stated.
18. For a product defect, assess the supplied Section 2(10) definition.
19. For failed repair/service, separately assess Section 2(11); do not
    substitute a product-liability definition for deficiency in service.
20. If warranty is mentioned, assess the supplied Section 2(20) definition
    and explain that the actual warranty terms and provider matter.
21. If remedies are requested, explain only remedies supported by the
    supplied Section 39 text and make clear that the Commission decides
    based on evidence and applicable conditions.
22. Do not allege refusal to take back goods, refusal of refund, misleading
    warranty promises, or unfair trade practice unless the complaint states
    facts supporting that specific allegation.
23. Do not list definitions as separate claims when they add no practical
    guidance. Explain how each relevant provision connects to the facts.
24. Recommend a written complaint to the relevant seller/manufacturer/
    authorised service channel before escalation, unless the facts show
    that this step has already been taken or is inappropriate.
25. Missing information must be limited to facts that could change the
    assessment: invoice, warranty card/terms, service job sheets, dates,
    complaint numbers, and written responses. Do not ask about refund
    refusal unless a return/refund request is actually alleged.
26. Do not state that a bill was not issued merely because the complaint
    does not mention one; ask whether the purchase proof is available.
27. For a defective product, include a distinct defect analysis where the
    supplied Section 2(10) evidence supports it. Do not omit it merely
    because another issue is more prominent.
28. Section 39 evidence must be read literally. Do not describe it as a
    penalty provision or claim it applies to misleading advertisements
    unless the supplied text actually says so. Explain only remedies
    explicitly present in the selected Section 39 text.
29. Do not create a standalone 'consumer dispute' claim from a definition
    unless it materially helps answer the consumer's question.
30. For a warranty complaint, recommend a written claim to the warrantor/
    manufacturer and authorised service channel, ask for a permanent
    repair or other resolution available under the actual warranty, and
    preserve service job sheets and complaint references.
31. Do not advise immediately filing a case as the first step where a
    written warranty complaint and escalation remain practical options.
32. If an expected statutory provision has been selected as evidence and
    is directly relevant to the stated facts, explain its legal significance
    in the answer. In a warranty complaint, do not silently omit Section
    2(20): explain that it defines an express warranty and that the actual
    warranty wording, coverage, exclusions, and responsible warrantor must
    be checked. Do not invent any warranty term.
33. Do not treat two unsuccessful service visits, by themselves, as
    conclusive proof of deficiency in service. Explain that they may support
    a deficiency allegation depending on the service obligation, warranty
    terms, reason for non-resolution, and evidence of the visits and follow-up.
34. When describing Section 39 remedies, identify them as possible orders
    the District Commission may make after considering the complaint,
    evidence, statutory conditions, and its findings. Do not imply that the
    consumer automatically qualifies for every listed remedy. Cite only the
    exact selected Section 39 chunks that support each remedy named.
35. For an unresolved warranty repair, make the first practical step
    concrete: send a dated written complaint to the manufacturer/warrantor
    and authorised service channel, describe the cooling fault, list both
    service-visit dates or job-sheet numbers, attach available proof, and
    request a permanent repair or another resolution available under the
    actual warranty. Ask for a written response and retain acknowledgement.
    Do not invent a mandatory response deadline.

Return ONLY valid JSON in this exact structure:
{
  "practical_steps": ["..."],
  "legal_claims": [
    {
      "topic": "...",
      "text": "...",
      "evidence_ids": ["EXACT_EVIDENCE_ID"]
    }
  ],
  "missing_information": ["..."],
  "limitations": ["..."]
}

If no legal claim is supported, use an empty legal_claims array.
Do not add Markdown fences or explanatory text outside the JSON.
"""


# ============================================================
# 3. INPUT
# ============================================================

def get_multiline_input():
    print("\n" + "=" * 72)
    print("ENTER YOUR CONSUMER COMPLAINT")
    print("=" * 72)
    print("Paste the complaint. Press ENTER on an empty line to finish.\n")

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
        raise ValueError("No complaint was entered.")
    return question


def get_expansion_queries(question):
    print("\nAdd retrieval queries, one per line.")
    print("Use queries that search for legal concepts or remedies.")
    print("Press ENTER on an empty line when finished.")
    queries = [question]

    while True:
        try:
            item = input("Additional query: ").strip()
        except EOFError:
            break
        if not item:
            break
        if item not in queries:
            queries.append(item)

    return queries


# ============================================================
# 4. CONFIGURE BASE MODULE IN MEMORY
# ============================================================

def configure_base(queries):
    base.EMBEDDING_MODEL = EMBEDDING_MODEL
    base.EMBEDDING_MAX_LENGTH = EMBEDDING_MAX_LENGTH
    base.CROSS_ENCODER_MODEL = CROSS_ENCODER_MODEL
    base.CROSS_ENCODER_DEVICE = CROSS_ENCODER_DEVICE
    base.CROSS_ENCODER_MAX_LENGTH = CROSS_ENCODER_MAX_LENGTH

    base.FAISS_TOP_K_PER_QUERY = FAISS_TOP_K_PER_QUERY
    base.BM25_TOP_K_PER_QUERY = BM25_TOP_K_PER_QUERY
    base.RRF_K = RRF_K
    base.MAX_CANDIDATES = MAX_CANDIDATES
    base.RERANK_TOP_K = RERANK_TOP_K
    base.BATCH_SIZE = BATCH_SIZE

    base.QUERY = queries[0]
    base.EXPANDED_QUERIES = queries
    base.QUERY_WEIGHTS = (
        [ORIGINAL_QUERY_WEIGHT]
        + [EXPANSION_QUERY_WEIGHT] * (len(queries) - 1)
    )

    base.KB_PATH = KB_PATH
    base.FAISS_INDEX_PATH = FAISS_INDEX_PATH
    base.FAISS_MAPPING_PATH = FAISS_MAPPING_PATH


# ============================================================
# 5. LOAD DATA AND RETRIEVAL COMPONENTS
# ============================================================

def load_knowledge_base():
    print("\n[1] Loading knowledge base...")
    with open(KB_PATH, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list) or not records:
        raise ValueError("Knowledge base must be a non-empty JSON list.")

    lookup = {}
    duplicate_ids = []

    for record in records:
        if not isinstance(record, dict):
            continue
        chunk_id = record.get("chunk_id")
        if not chunk_id:
            continue
        if chunk_id in lookup:
            duplicate_ids.append(chunk_id)
        lookup[chunk_id] = record

    if duplicate_ids:
        raise ValueError(
            "Duplicate chunk IDs found in knowledge base: "
            + ", ".join(sorted(set(duplicate_ids))[:10])
        )

    eligible = [
        r for r in records
        if r.get("embedding_eligible") is True
        and r.get("chunk_id")
        and isinstance(r.get("text"), str)
        and r["text"].strip()
    ]

    print("Total KB records:", len(records))
    print("Embedding-eligible records:", len(eligible))
    print("Unique lookup records:", len(lookup))
    return records, lookup, eligible


def load_retrieval_components(eligible_records):
    print("\n[2] Loading FAISS index and mapping...")

    if not FAISS_INDEX_PATH.exists():
        raise FileNotFoundError(FAISS_INDEX_PATH)
    if not FAISS_MAPPING_PATH.exists():
        raise FileNotFoundError(FAISS_MAPPING_PATH)

    index = faiss.read_index(str(FAISS_INDEX_PATH))
    mapping_data = base.load_json(FAISS_MAPPING_PATH)
    mapping_records = base.extract_mapping_records(mapping_data)
    mapping_records = sorted(mapping_records, key=lambda x: x["row"])
    mapping = [x["chunk_id"] for x in mapping_records]

    if index.ntotal != len(mapping):
        raise ValueError(
            f"FAISS vectors ({index.ntotal}) != mapping rows ({len(mapping)})."
        )
    if index.d != 384:
        raise ValueError(f"Unexpected FAISS dimension: {index.d}")
    if len(set(mapping)) != len(mapping):
        raise ValueError("Duplicate IDs found in FAISS mapping.")

    eligible_ids = {r["chunk_id"] for r in eligible_records}
    missing = [cid for cid in mapping if cid not in eligible_ids]
    if missing:
        raise ValueError(
            f"{len(missing)} FAISS IDs are not in the eligible KB set. "
            f"Examples: {missing[:5]}"
        )

    # BM25 corpus is built from the same eligible record population.
    # Its own corpus_ids list preserves the BM25 row mapping.
    corpus_ids = [r["chunk_id"] for r in eligible_records]
    corpus = [base.tokenize(r["text"]) for r in eligible_records]
    bm25 = BM25Okapi(corpus)

    print("FAISS vectors:", index.ntotal)
    print("FAISS dimension:", index.d)
    print("FAISS mapping integrity: PASS")
    print("BM25 records:", len(corpus_ids))

    return index, mapping, bm25, corpus_ids


def load_models():
    print("\n[3] Loading embedding model...")
    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")
    embedder.max_seq_length = EMBEDDING_MAX_LENGTH

    print("\n[4] Loading CrossEncoder...")
    cross_encoder = CrossEncoder(
        CROSS_ENCODER_MODEL,
        device=CROSS_ENCODER_DEVICE,
        max_length=CROSS_ENCODER_MAX_LENGTH
    )
    return embedder, cross_encoder


# ============================================================
# 6. HYBRID MULTI-QUERY RETRIEVAL
# ============================================================

def run_retrieval(
    queries, embedding_model, faiss_index, mapping, bm25, corpus_ids
):
    print("\n[5] Running multi-query hybrid retrieval...")
    start = time.time()

    fused, query_details = base.retrieve_candidates(
        queries,
        embedding_model,
        faiss_index,
        mapping,
        bm25,
        corpus_ids
    )

    elapsed = time.time() - start
    print("Unique fused candidates:", len(fused))
    print("Retrieval time:", round(elapsed, 2), "seconds")
    return fused, query_details, elapsed


# ============================================================
# 7. ONE-PASS MULTI-QUERY CROSS-ENCODER RERANKING
# ============================================================

def prepare_candidate(candidate, kb_lookup):
    chunk_id = candidate.get("chunk_id")
    record = kb_lookup.get(chunk_id)

    if record is None:
        return None, "NOT_FOUND_IN_KB"

    text = record.get("text")
    if not isinstance(text, str) or not text.strip():
        return None, "EMPTY_TEXT"

    if base.is_retrieval_only(text):
        return None, "RETRIEVAL_ONLY_TEXT"

    merged = dict(candidate)
    merged.update({
        "text": text,
        "chunk_type": record.get("chunk_type"),
        "source_document": record.get("source_document"),
        "source_version": record.get("source_version"),
        "source_pages": record.get("source_pages"),
        "parent_chunk_id": record.get("parent_chunk_id"),
        "candidate_type": base.classify_candidate(record),
        "kb_metadata": {
            k: v for k, v in record.items()
            if k not in {"text", "embedding", "embedding_vector"}
        }
    })
    return merged, None


def run_reranking(queries, fused_candidates, kb_lookup, cross_encoder):
    if isinstance(queries, str) or not isinstance(queries, (list, tuple)):
        raise TypeError("queries must be a list or tuple of query strings.")

    queries = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
    if not queries:
        raise ValueError("No valid queries supplied.")

    start = time.time()
    candidates = fused_candidates[:MAX_CANDIDATES]
    prepared = []
    excluded = []

    for candidate in candidates:
        record, reason = prepare_candidate(candidate, kb_lookup)
        if reason:
            excluded.append({
                "chunk_id": candidate.get("chunk_id"),
                "reason": reason
            })
        else:
            prepared.append(record)

    if not prepared:
        raise RuntimeError("No eligible candidates available for reranking.")

    weights = (
        [ORIGINAL_QUERY_WEIGHT]
        + [EXPANSION_QUERY_WEIGHT] * (len(queries) - 1)
    )
    total_weight = sum(weights)

    pairs = []
    for record in prepared:
        for query in queries:
            pairs.append([query, record["text"]])

    print("\n[6] ONE-PASS MULTI-QUERY CROSS-ENCODER")
    print("Candidates:", len(prepared))
    print("Queries per candidate:", len(queries))
    print("CrossEncoder pairs:", len(pairs))

    scores = cross_encoder.predict(
        pairs,
        batch_size=BATCH_SIZE,
        show_progress_bar=True
    )

    if len(scores) != len(pairs):
        raise RuntimeError(
            f"CrossEncoder returned {len(scores)} scores for {len(pairs)} pairs."
        )

    position = 0
    for record in prepared:
        per_query = {}
        weighted_total = 0.0

        for query_index, weight in enumerate(weights, start=1):
            score = float(scores[position])
            position += 1
            per_query[f"query_{query_index}"] = score
            weighted_total += score * weight

        record["query_specific_scores"] = per_query
        record["multi_query_score"] = weighted_total / total_weight

    reranked = sorted(
        prepared,
        key=lambda r: (
            -r["multi_query_score"],
            -float(r.get("rrf_score", 0.0)),
            r.get("chunk_id", "")
        )
    )

    for rank, record in enumerate(reranked, start=1):
        record["multi_query_rank"] = rank

    elapsed = time.time() - start
    print("Reranked candidates:", len(reranked))
    print("Excluded candidates:", len(excluded))
    print("CrossEncoder prediction calls: 1")
    print("Reranking time:", round(elapsed, 2), "seconds")

    return reranked[:RERANK_TOP_K], reranked, excluded, elapsed


# ============================================================
# 8. CONSERVATIVE APPLICABILITY FILTERS
# ============================================================

def normalized_source_text(record):
    fields = [
        record.get("chunk_id", ""),
        record.get("source_document", ""),
        record.get("chunk_type", ""),
        record.get("text", "")
    ]
    return " ".join(str(x) for x in fields if x).lower()


def complaint_has_online_transaction(question):
    q = question.lower()
    indicators = [
        "online", "e-commerce", "ecommerce", "marketplace",
        "shopping platform", "website", "mobile app",
        "ordered from an app", "ordered from a website",
        "online shopping", "internet purchase"
    ]
    return any(x in q for x in indicators)


def complaint_alleges_product_liability_harm(question):
    q = question.lower()
    indicators = [
        "injury", "injured", "hurt", "illness", "sick",
        "hospital", "medical treatment", "death", "died",
        "bodily harm", "physical harm", "property damage",
        "house caught fire", "electric shock", "burn"
    ]
    return any(x in q for x in indicators)


def complaint_mentions_refused_return_or_refund(question):
    q = question.lower()
    asks_return = any(x in q for x in [
        "return", "take back", "withdraw", "refund",
        "money back", "return request"
    ])
    refusal = any(x in q for x in [
        "refus", "reject", "denied", "declined",
        "would not accept", "will not accept", "not accepting"
    ])
    return asks_return and refusal


def applicability_exclusion_reason(record, question):
    source = normalized_source_text(record)
    chunk_id = str(record.get("chunk_id", "")).upper()

    ecommerce_source = (
        chunk_id.startswith("ECOM_")
        or "e-commerce rules" in source
        or "ecommerce rules" in source
        or "consumer protection (e-commerce)" in source
    )
    if ecommerce_source and not complaint_has_online_transaction(question):
        return "E_COMMERCE_TRANSACTION_NOT_ESTABLISHED"

    product_liability_source = (
        "product liability" in source
        or chunk_id.startswith("CPA_2019_S08")
    )
    if (
        product_liability_source
        and not complaint_alleges_product_liability_harm(question)
    ):
        return "PRODUCT_LIABILITY_HARM_NOT_ESTABLISHED"

    conditional_return_source = (
        "refuse to take back" in source
        or "withdraw defective goods" in source
        or "refund the consideration paid" in source
    )
    if (
        conditional_return_source
        and not complaint_mentions_refused_return_or_refund(question)
    ):
        return "RETURN_OR_REFUND_REFUSAL_NOT_ESTABLISHED"

    # Section 2(47) is fact-sensitive. Do not include it merely because
    # the product is defective or a service visit was unsuccessful.
    if chunk_id.startswith("CPA_2019_S002_D047"):
        q = question.lower()
        unfair_practice_facts = any(term in q for term in (
            "overcharg", "mrp", "false advertisement", "misleading",
            "false warranty", "false guarantee", "refused refund",
            "refuse refund", "refused to take back", "return request",
            "wrong model", "different model delivered"
        ))
        if not unfair_practice_facts:
            return "UNFAIR_TRADE_PRACTICE_FACTS_NOT_ESTABLISHED"

    # Definitions that do not create a useful issue in the complaint
    # should not displace the operative defect/deficiency/warranty/remedy rules.
    if chunk_id.startswith("CPA_2019_S002_D038") and not any(
        term in question.lower() for term in ("product liability", "product service provider")
    ):
        return "PRODUCT_SERVICE_PROVIDER_DEFINITION_NOT_NEEDED"

    return None


# ============================================================
# 9. EVIDENCE SELECTION
# ============================================================

def is_generalqa(record):
    return (
        record.get("candidate_type") == "SUPPORTING_GUIDANCE_CANDIDATE"
        or str(record.get("chunk_id", "")).upper().startswith("GENERALQA")
    )


def is_primary_legal_source(record):
    cid = str(record.get("chunk_id", "")).upper()
    text = str(record.get("text", "")).lower()
    return (
        (cid.startswith(("CPA_", "ECOM_", "CDRC_"))
         and "preamble" not in cid
         and "preamble" not in text)
        and not is_generalqa(record)
    )


def expected_provision_targets(question):
    """Return provision anchors required by the facts; these are retrieval targets, not conclusions."""
    q = question.lower()
    targets = []
    product_problem = any(x in q for x in (
        "defect", "defective", "stopped", "not working", "does not work",
        "not cooling", "cooling", "fault", "malfunction", "wrong model",
        "damaged", "broken", "overcharg", "mrp", "charged more"
    ))
    service_problem = any(x in q for x in (
        "service", "repair", "technician", "service centre", "service center",
        "failed to fix", "not fixed", "not repaired", "multiple visits"
    ))
    warranty = any(x in q for x in ("warranty", "guarantee"))
    asks_remedy = any(x in q for x in (
        "what can i do", "what should i do", "remedy", "refund", "replace",
        "replacement", "compensation", "resolve", "unresolved", "not fixed"
    ))
    if product_problem:
        targets.append(("DEFECT", "CPA_2019_S002_D010"))
    if service_problem:
        targets.append(("DEFICIENCY", "CPA_2019_S002_D011"))
    if warranty:
        targets.append(("WARRANTY", "CPA_2019_S002_D020"))
    if asks_remedy or product_problem or service_problem:
        targets.append(("REMEDIES", "CPA_2019_S039"))
    return targets


def make_evidence_record(record, rank, concepts, selection_reason):
    return {
        "evidence_rank": rank,
        "chunk_id": record["chunk_id"],
        "candidate_type": record.get("candidate_type", "PRIMARY_LEGAL_SOURCE"),
        "chunk_type": record.get("chunk_type"),
        "source_document": record.get("source_document"),
        "source_version": record.get("source_version"),
        "source_pages": record.get("source_pages"),
        "multi_query_score": record.get("multi_query_score"),
        "query_specific_scores": record.get("query_specific_scores", {}),
        "rrf_score": record.get("rrf_score"),
        "retrieval_query_count": record.get("retrieval_query_count"),
        "text": record["text"],
        "covered_concepts": concepts,
        "selection_reason": selection_reason,
        "is_primary_legal_source": is_primary_legal_source(record),
        "is_generalqa": is_generalqa(record)
    }


def select_evidence(reranked, question, kb_lookup):
    print("\n[7] Selecting applicable evidence...")
    skipped = []
    eligible = []
    seen = set()

    for record in reranked:
        cid = str(record.get("chunk_id", ""))
        if cid in seen:
            continue
        seen.add(cid)
        reason = applicability_exclusion_reason(record, question)
        if reason:
            skipped.append({"chunk_id": cid, "reason": reason})
            continue
        if not is_primary_legal_source(record) and not is_generalqa(record):
            skipped.append({"chunk_id": cid, "reason": "NON_PRIMARY_OR_PREAMBLE_SOURCE"})
            continue
        eligible.append(record)

    targets = expected_provision_targets(question)
    print("Expected legal concepts:", [x[0] for x in targets])

    selected = []
    selected_ids = set()
    coverage = {}

    # First pass: select the best reranked source for each required legal provision.
    # If retrieval missed a required provision, recover its exact statutory chunk
    # from the existing KB rather than silently claiming that concept is covered.
    for concept, anchor in targets:
        match = next((r for r in eligible if str(r.get("chunk_id", "")).startswith(anchor)), None)
        reason = "RERANKED_PROVISION_MATCH"
        if match is None:
            kb_match = next((r for cid, r in kb_lookup.items()
                             if str(cid).startswith(anchor)
                             and isinstance(r.get("text"), str)
                             and r.get("text", "").strip()), None)
            if kb_match is not None:
                match = dict(kb_match)
                match["candidate_type"] = "PRIMARY_LEGAL_SOURCE"
                match["multi_query_score"] = None
                match["query_specific_scores"] = {}
                match["rrf_score"] = None
                match["retrieval_query_count"] = 0
                reason = "STATUTORY_KB_COVERAGE_RECOVERY_NOT_RERANKED"
        if match is not None and match.get("chunk_id") not in selected_ids:
            selected.append((match, {concept}, reason))
            selected_ids.add(match["chunk_id"])
            coverage[concept] = match["chunk_id"]
        else:
            coverage[concept] = None

    # Section 39 is split across multiple KB chunks. Add only those
    # operative remedy clauses whose own text discusses a remedy relevant
    # to this complaint; do not fill the context with unrelated provisions.
    q_lower = question.lower()
    remedy_terms = (
        "remove the defect", "remove defects", "remove the deficiency",
        "replacement", "replace the goods", "refund", "return the price",
        "compensation", "repair", "discontinue the defect"
    )
    section39_candidates = [
        r for r in eligible
        if str(r.get("chunk_id", "")).startswith("CPA_2019_S039")
        and r.get("chunk_id") not in selected_ids
        and any(term in str(r.get("text", "")).lower() for term in remedy_terms)
    ]
    # Retrieval-ranked Section 39 chunks first, then exact KB chunks if
    # retrieval did not surface enough relevant clauses.
    for record in section39_candidates:
        if len(selected) >= EVIDENCE_TOP_K:
            break
        selected.append((record, {"REMEDIES"}, "RERANKED_SECTION39_REMEDY"))
        selected_ids.add(record["chunk_id"])

    if len(selected) < EVIDENCE_TOP_K:
        kb_section39 = [
            r for cid, r in kb_lookup.items()
            if str(cid).startswith("CPA_2019_S039")
            and cid not in selected_ids
            and isinstance(r.get("text"), str)
            and any(term in r["text"].lower() for term in remedy_terms)
        ]
        for record in kb_section39:
            if len(selected) >= EVIDENCE_TOP_K:
                break
            selected.append((record, {"REMEDIES"}, "STATUTORY_KB_REMEDY_RECOVERY_NOT_RERANKED"))
            selected_ids.add(record["chunk_id"])

    # GeneralQA is optional. Use it only if there is room after relevant
    # statutory evidence; never pad the evidence set with unrelated law.
    if len(selected) < EVIDENCE_TOP_K:
        for record in eligible:
            if is_generalqa(record) and record.get("chunk_id") not in selected_ids:
                selected.append((record, set(), "SUPPLEMENTARY_GENERALQA"))
                selected_ids.add(record.get("chunk_id"))
                break

    evidence = [
        make_evidence_record(record, i, concepts, reason)
        for i, (record, concepts, reason) in enumerate(selected, start=1)
    ]

    covered = [c for c, cid in coverage.items() if cid]
    missing = [c for c, cid in coverage.items() if not cid]
    print("Selected evidence:", len(evidence))
    print("Primary legal sources:", sum(x["is_primary_legal_source"] for x in evidence))
    print("GeneralQA sources:", sum(x["is_generalqa"] for x in evidence))
    print("Covered concepts:", covered)
    print("Missing concepts:", missing)
    for item in evidence:
        print(f"{item['evidence_rank']}. {item['chunk_id']} | {sorted(item['covered_concepts'])} | {item['selection_reason']}")

    if not any(x["is_primary_legal_source"] for x in evidence):
        raise RuntimeError("No primary legal source selected; generation stopped.")
    return evidence, skipped, {"expected": [x[0] for x in targets], "covered": covered, "missing": missing, "provision_ids": coverage}


# ============================================================
# 10. GENERATION
# ============================================================

def format_evidence(evidence):
    blocks = []
    for item in evidence:
        blocks.append(
            f"\n[EVIDENCE_ID: {item['chunk_id']}]\n"
            f"[SOURCE_TYPE: {item.get('candidate_type')}]\n"
            f"[CHUNK_TYPE: {item.get('chunk_type')}]\n"
            f"[SOURCE_DOCUMENT: {item.get('source_document')}]\n"
            f"[SOURCE_VERSION: {item.get('source_version')}]\n"
            f"{item['text']}\n"
            f"[END_EVIDENCE]\n"
        )
    return "\n".join(blocks)


def build_user_prompt(question, evidence):
    return f"""
CONSUMER COMPLAINT:
{question}

SUPPLIED EVIDENCE:
{format_evidence(evidence)}

Analyse the complaint using ONLY the supplied evidence.

Give practical steps, legally supported claims, exact evidence IDs,
missing information, and limitations.

Do not infer facts not stated in the complaint.
Do not treat a conditional provision as applicable unless its
conditions are established by the complaint.
If the supplied evidence does not support a legal conclusion,
do not make that claim.

Return only the JSON structure specified in the system message.
"""


def call_ollama(question, evidence):
    payload = {
        "model": LLM_MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(question, evidence)}
        ],
        "options": {
            "temperature": TEMPERATURE,
            "num_ctx": NUM_CTX,
            "num_predict": NUM_PREDICT
        }
    }

    print("\n[8] Generating answer with Ollama...")
    start = time.time()
    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=OLLAMA_TIMEOUT
    )
    response.raise_for_status()
    result = response.json()
    elapsed = time.time() - start

    content = result.get("message", {}).get("content", "")
    if not content.strip():
        raise RuntimeError("Ollama returned empty content.")

    try:
        generated = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Ollama did not return valid JSON. Raw response:\n" + content
        ) from exc

    if not isinstance(generated, dict):
        raise RuntimeError("Generated JSON must be an object.")

    usage = {
        "elapsed_seconds": round(elapsed, 2),
        "prompt_eval_count": result.get("prompt_eval_count"),
        "output_tokens": result.get("eval_count"),
        "tokens_per_second": (
            round(result["eval_count"] / elapsed, 2)
            if result.get("eval_count") and elapsed > 0 else None
        ),
        "model": LLM_MODEL
    }
    return generated, usage


def as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def normalize_generation(data):
    if not isinstance(data, dict):
        raise ValueError("Generated answer must be a JSON object.")

    claims = []
    for claim in as_list(data.get("legal_claims")):
        if not isinstance(claim, dict):
            continue
        claims.append({
            "topic": str(claim.get("topic", "Unspecified")),
            "text": str(claim.get("text", "")),
            "evidence_ids": as_list(claim.get("evidence_ids"))
        })

    return {
        "practical_steps": [str(x) for x in as_list(data.get("practical_steps"))],
        "legal_claims": claims,
        "missing_information": [
            str(x) for x in as_list(data.get("missing_information"))
        ],
        "limitations": [str(x) for x in as_list(data.get("limitations"))]
    }


# ============================================================
# 11. CITATION AUDIT
# ============================================================

def audit_citations(generated, evidence):
    valid_ids = {item["chunk_id"] for item in evidence}
    invalid = []
    claims_without_citations = []
    cited = []

    for index, claim in enumerate(generated["legal_claims"], start=1):
        ids = claim.get("evidence_ids", [])
        if not ids:
            claims_without_citations.append(index)

        for evidence_id in ids:
            if not isinstance(evidence_id, str) or evidence_id not in valid_ids:
                invalid.append(str(evidence_id))
            else:
                cited.append(evidence_id)

    return {
        "valid_evidence_ids": sorted(valid_ids),
        "cited_evidence_ids": sorted(set(cited)),
        "invalid_evidence_ids": sorted(set(invalid)),
        "claims_without_citations": claims_without_citations,
        "citation_id_structural_pass": (
            not invalid and not claims_without_citations
        ),
        "semantic_support_verified": False,
        "note": (
            "Structural validation checks whether IDs were supplied. "
            "It does not verify whether each source supports its claim."
        )
    }


# ============================================================
# 12. REPORT AND DISPLAY
# ============================================================

def json_safe(value):
    """Convert nested non-JSON values from retrieval metadata to JSON types."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return [json_safe(v) for v in sorted(value, key=lambda x: str(x))]
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    # Support NumPy scalar/array values without making NumPy mandatory here.
    if hasattr(value, "item") and callable(value.item):
        try:
            return json_safe(value.item())
        except (ValueError, TypeError):
            pass
    if hasattr(value, "tolist") and callable(value.tolist):
        try:
            return json_safe(value.tolist())
        except (ValueError, TypeError):
            pass
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def save_report(report):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = OUTPUT_DIR / f"interactive_corrected_{stamp}.json"
    safe_report = json_safe(report)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(safe_report, f, indent=2, ensure_ascii=False, allow_nan=False)
    print("\nReport saved:", path)
    return path


def display_answer(generated, audit):
    print("\n" + "=" * 72)
    print("GENERATED CONSUMER GUIDANCE")
    print("=" * 72)

    print("\nPRACTICAL STEPS")
    for i, item in enumerate(generated["practical_steps"], start=1):
        print(f"{i}. {item}")

    print("\nLEGAL CLAIMS")
    for i, claim in enumerate(generated["legal_claims"], start=1):
        print(f"\n{i}. {claim['topic']}")
        print(claim["text"])
        print("Evidence:", claim["evidence_ids"])

    print("\nMISSING INFORMATION")
    for item in generated["missing_information"]:
        print("-", item)

    print("\nLIMITATIONS")
    for item in generated["limitations"]:
        print("-", item)

    print("\nCITATION ID STRUCTURAL PASS:", audit["citation_id_structural_pass"])
    print("INVALID IDS:", audit["invalid_evidence_ids"])
    print("CLAIMS WITHOUT CITATIONS:", audit["claims_without_citations"])
    print("SEMANTIC SUPPORT VERIFIED:", audit["semantic_support_verified"])


# ============================================================
# 13. MAIN
# ============================================================

def main():
    print("=" * 72)
    print("CORRECTED INTERACTIVE RETRIEVAL-TO-GENERATION")
    print("=" * 72)
    print("LLM:", LLM_MODEL)
    print("Embedding:", EMBEDDING_MODEL)
    print("CrossEncoder:", CROSS_ENCODER_MODEL)

    question = get_multiline_input()
    queries = get_expansion_queries(question)
    configure_base(queries)

    print("\nRETRIEVAL QUERIES")
    for i, query in enumerate(queries, start=1):
        print(f"{i}. {query}")

    total_start = time.time()

    records, kb_lookup, eligible_records = load_knowledge_base()
    index, mapping, bm25, corpus_ids = load_retrieval_components(
        eligible_records
    )
    embedding_model, cross_encoder = load_models()

    fused, retrieval_details, retrieval_time = run_retrieval(
        queries, embedding_model, index, mapping, bm25, corpus_ids
    )

    top_reranked, full_reranked, excluded, reranking_time = run_reranking(
        queries, fused, kb_lookup, cross_encoder
    )

    evidence, applicability_skipped, evidence_coverage = select_evidence(
        full_reranked, question, kb_lookup
    )

    generated_raw, generation_usage = call_ollama(question, evidence)
    generated = normalize_generation(generated_raw)
    audit = audit_citations(generated, evidence)

    total_time = time.time() - total_start

    report = {
        "version": "INTERACTIVE_CORRECTED_V5_WARRANTY_DEFICIENCY_REMEDY_PRECISION",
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
            "original_query_weight": ORIGINAL_QUERY_WEIGHT,
            "expansion_query_weight": EXPANSION_QUERY_WEIGHT,
            "embedding_model": EMBEDDING_MODEL,
            "cross_encoder_model": CROSS_ENCODER_MODEL,
            "llm_model": LLM_MODEL
        },
        "performance": {
            "knowledge_base_records": len(records),
            "eligible_records": len(eligible_records),
            "fused_candidates": len(fused),
            "reranked_candidates": len(full_reranked),
            "excluded_before_reranking": len(excluded),
            "selected_evidence": len(evidence),
            "primary_legal_evidence": sum(
                x.get("is_primary_legal_source", False) for x in evidence
            ),
            "generalqa_evidence": sum(
                x.get("is_generalqa", False) for x in evidence
            ),
            "cross_encoder_prediction_calls": 1,
            "cross_encoder_pairs": len(full_reranked) * len(queries),
            "retrieval_time_seconds": round(retrieval_time, 2),
            "reranking_time_seconds": round(reranking_time, 2),
            "generation": generation_usage,
            "total_time_seconds": round(total_time, 2)
        },
        "retrieval_details": retrieval_details,
        "fused_candidates": fused,
        "top_reranked_candidates": top_reranked,
        "full_reranked_candidates": (
            full_reranked if SAVE_FULL_RERANKED_POOL else []
        ),
        "excluded_before_reranking": excluded,
        "applicability_skipped_candidates": applicability_skipped,
        "selected_evidence": evidence,
        "evidence_coverage_audit": evidence_coverage,
        "generated_answer": generated,
        "citation_audit": audit,
        "limitations": [
            "CrossEncoder scores are relevance scores, not probabilities.",
            "Applicability filters are conservative text-based safeguards, not legal adjudication.",
            "Citation-ID structural validation does not establish semantic support.",
            "Every generated legal claim requires manual source-to-claim review.",
            "The knowledge base may omit relevant statutes or facts.",
            "This evaluation script does not establish production readiness."
        ],
        "original_kb_modified": False,
        "original_faiss_index_modified": False,
        "v2_script_modified": False
    }

    display_answer(generated, audit)
    save_report(report)

    print("\n" + "=" * 72)
    print("TEST COMPLETED")
    print("=" * 72)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest interrupted.")
    except Exception as exc:
        print("\nTEST FAILED:", type(exc).__name__, str(exc))
        traceback.print_exc()
        sys.exit(1)
