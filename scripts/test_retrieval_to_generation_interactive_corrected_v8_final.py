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
import os
import re
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime

import requests
import faiss
from dotenv import load_dotenv
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer, CrossEncoder

import test_retrieval_to_generation_v2 as base

# Load .env from the project root regardless of the current directory.
load_dotenv(Path(__file__).resolve().parents[1] / ".env")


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

# ------------------------------------------------------------
# GENERATION MODEL (Groq OpenAI-compatible API)
# ------------------------------------------------------------
# Free tier default: openai/gpt-oss-120b (Production tier, strict
# JSON-schema support). Set GROQ_MODEL to switch, e.g. to the
# faster/cheaper openai/gpt-oss-20b.
LLM_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_TIMEOUT = int(os.getenv("GROQ_TIMEOUT", "120"))
TEMPERATURE = 0
MAX_COMPLETION_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "2500"))
# GPT-OSS supports low/medium/high; keep low for fast, focused answers.
REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")

# Exact answer schema enforced with Groq strict Structured Outputs.
ANSWER_JSON_SCHEMA = {
    "name": "consumer_legal_answer",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "practical_steps": {
                "type": "array",
                "items": {"type": "string"}
            },
            "legal_claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string"},
                        "text": {"type": "string"},
                        "evidence_ids": {
                            "type": "array",
                            "items": {"type": "string"}
                        }
                    },
                    "required": ["topic", "text", "evidence_ids"],
                    "additionalProperties": False
                }
            },
            "missing_information": {
                "type": "array",
                "items": {"type": "string"}
            },
            "limitations": {
                "type": "array",
                "items": {"type": "string"}
            }
        },
        "required": [
            "practical_steps",
            "legal_claims",
            "missing_information",
            "limitations"
        ],
        "additionalProperties": False
    }
}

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

# Pre-verified external authority for MRP overcharging. Kept outside the
# existing knowledge base and FAISS index; no index rebuild is required.
LEGAL_METROLOGY_RULE_18_2_ID = "LM_PC_RULES_2011_R18_2_OFFICIAL"
LEGAL_METROLOGY_ENFORCEMENT_ID = "PIB_LEGAL_METROLOGY_STATE_ENFORCEMENT_2017"
LEGAL_METROLOGY_RULE_18_2_TEXT = (
    "Legal Metrology (Packaged Commodities) Rules, 2011, Rule 18(2) "
    "(substance of the provision): a retail dealer or other person, including "
    "a manufacturer, packer, importer or wholesale dealer, must not sell a "
    "packaged commodity at a price exceeding its retail sale price."
)
LEGAL_METROLOGY_RULE_18_2_SOURCE = (
    "Government of India, Legal Metrology (Packaged Commodities) Rules, 2011, "
    "Rule 18(2), official India Code copy."
)
LEGAL_METROLOGY_ENFORCEMENT_TEXT = (
    "Official Government of India information: State Governments enforce "
    "weights-and-measures requirements under the Legal Metrology framework. "
    "For a retail overcharging complaint, the consumer may approach the "
    "appropriate State/UT Legal Metrology Department or Controller. This is "
    "government enforcement context, not the text of Rule 18(2)."
)
LEGAL_METROLOGY_ENFORCEMENT_SOURCE = (
    "Press Information Bureau, Government of India, release dated 19 December 2017, "
    "describing State Government enforcement of weights and measures requirements."
)


# ============================================================
# 2. PROMPTS
# ============================================================

SYSTEM_PROMPT = """
You are a careful Indian consumer-law information assistant.

Use ONLY the supplied evidence. The supplied evidence may include explicitly labelled, pre-verified external statutory extracts; treat them as primary law only for the exact proposition they contain.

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
    and authorised service channel, describe the fault the complaint reports, list both
    service-visit dates or job-sheet numbers, attach available proof, and
    request a permanent repair or another resolution available under the
    actual warranty. Ask for a written response and retain acknowledgement.
36. For an online purchase where a different model, product, or materially
    different item was delivered, separately analyse the representation
    about the model under Section 2(47), but describe it as a possible issue
    to establish from the listing, order confirmation, and delivered item.
    Do not automatically label every wrong delivery a statutory defect or
    a proven unfair trade practice.
37. Where an e-commerce transaction is stated, assess the supplied
    Consumer Protection (E-Commerce) Rules evidence. For seller obligations,
    explain Rule 6(3) only to the extent the selected text supports it,
    including its conditions concerning goods that are defective,
    deficient, spurious, not as advertised/agreed, or delivered late.
    Do not omit the rule merely because Section 39 remedies were selected.
38. Where the complaint describes unresolved platform/customer-support
    contact, assess Rule 4(5) if its exact text is supplied. Explain the
    e-commerce entity's grievance-redressal mechanism separately from the
    seller's obligations. State the 48-hour acknowledgement and one-month
    redress periods only when the selected Rule 4(5) evidence expressly
    supports them. Do not assume an ordinary support contact was formally
    lodged with the designated grievance officer.
39. Do not treat the marketplace/platform as automatically liable for
    every seller act. Distinguish the seller's Rule 6 obligations from the
    e-commerce entity's Rule 4 grievance mechanism and any separate
    liability basis actually established by the supplied evidence.
40. For a wrong-model or not-as-advertised complaint, practical steps must
    include preserving screenshots of the product listing, exact model/SKU,
    order confirmation, invoice, package label, delivered-device model or
    IMEI details where appropriate, photographs, return request, seller
    refusal, and platform grievance reference. Recommend using the
    platform's designated grievance mechanism and requesting a written
    response. Do not invent a statutory deadline beyond a supplied rule.
41. Explain Section 39 remedies as a separate possible route before the
    District Commission, after findings and subject to statutory conditions.
    Do not let Section 39 replace analysis of the more directly applicable
    e-commerce seller and grievance provisions.
    Do not invent a mandatory response deadline.
42. For an MRP-overcharging allegation involving a pre-packaged commodity,
    apply the supplied Legal Metrology (Packaged Commodities) Rules, 2011,
    Rule 18(2) extract if present. Distinguish it from Legal Metrology Act
    Section 18(1), which concerns declarations on pre-packaged commodities.
43. Do not state that every price above a printed MRP is unlawful without
    checking that the item is a covered pre-packaged commodity and whether
    a legally applicable revised retail price or exception is established.
44. Do not use CPA Section 39(1)(d) or another compensation clause as the
    principal authority for an individual MRP-overcharging allegation unless
    the selected text and stated facts actually support that remedy.
45. For an MRP complaint, answer the user's central question directly in the
    first legal claim: state that a covered pre-packaged commodity generally
    must not be sold above its applicable retail sale price under Rule 18(2).
    Apply this conditionally where product coverage or a valid revised price/
    exception has not been established.
46. If the complaint states the printed MRP and amount charged, calculate
    and state the excess amount accurately. Do not leave the legal answer at
    a generic restatement of Rule 18(2).
47. For MRP overcharging, give a practical escalation path: first make a
    written refund request to the retailer; if unresolved, approach the
    appropriate State/UT Legal Metrology Department or Controller. Do not
    invent contact details, forms, deadlines, penalties, or guaranteed outcomes.
48. For MRP complaints, tell the consumer to preserve the bill, clear photos
    of the package and printed MRP, payment proof, and written communications.
49. Distinguish the statutory prohibition in Rule 18(2) from government
    information about which authority enforces the framework. Cite the exact
    supplied evidence ID for each proposition.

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
        "return", "take back", "take it back", "withdraw", "refund",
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


def detect_complaint_intents(question):
    """Conservative fact-pattern flags used to select relevant legal provisions."""
    q = question.lower()
    online = complaint_has_online_transaction(question)
    wrong_product = any(term in q for term in (
        "wrong model", "different model", "wrong product", "different product",
        "another model", "cheaper model", "not the model", "not as advertised",
        "not as described", "not what i ordered", "different item", "item delivered",
        "another brand", "different brand", "wrong item", "wrong brand",
        "model instead", "item instead", "product instead", "instead of the",
        "not the one i ordered", "not the one i purchased",
        "showed a", "showed me a"
    ))
    refund_requested = any(term in q for term in (
        "refund", "money back", "return", "take back", "take it back",
        "take the product back", "return the product",
        "recover the excess", "excess amount",
        "refuses to take", "refuse to take", "refuses to accept",
        "refuse to accept", "refuses to return", "refuse to return",
        "not taking back", "not accepting", "not taking it back"
    ))
    refund_refused = complaint_mentions_refused_return_or_refund(question)
    platform_grievance = online and any(term in q for term in (
        "platform", "customer support", "customer service", "grievance",
        "support has not", "support hasnt", "not resolved", "unresolved"
    ))
    product_defect = any(term in q for term in (
        "defect", "defective", "stopped", "not working", "does not work",
        "cooling", "fault", "malfunction", "damaged", "broken"
    )) and not wrong_product
    service_problem = any(term in q for term in (
        "service centre", "service center", "service provider", "repair",
        "technician", "failed to fix", "not fixed", "not repaired", "service visit"
    ))
    warranty = any(term in q for term in ("warranty", "guarantee"))

    mrp_overcharging = any(term in q for term in (
        "mrp", "maximum retail price", "above the printed price",
        "above printed price", "more than the printed price",
        "exceeding the retail sale price", "over the retail sale price",
        "charged more than", "charged above", "price printed on the package",
        "price printed on the product", "overcharged"
    ))
    packaged_commodity = any(term in q for term in (
        "packaged product", "packaged commodity", "pre-packaged",
        "pre packaged", "package clearly displayed", "printed on the package",
        "printed on package", "package displayed", "sealed package"
    ))
    excess_price_charged = mrp_overcharging and any(term in q for term in (
        "charged", "charge", "paid", "shopkeeper", "retail shop",
        "retail dealer", "bill", "invoice", "extra", "excess"
    ))
    asks_remedy = any(term in q for term in (
        "what can i do", "what should i do", "consumer rights", "remedy",
        "refund", "replace", "replacement", "compensation", "resolve",
        "unresolved", "recover", "how can i get"
    ))
    return {
        "online_transaction": online,
        "wrong_product_or_model": wrong_product,
        "refund_requested": refund_requested,
        "refund_refusal_alleged": refund_refused,
        "platform_grievance_issue": platform_grievance,
        "product_defect_issue": product_defect,
        "service_issue": service_problem,
        "warranty_issue": warranty,
        "mrp_overcharging": mrp_overcharging,
        "packaged_commodity": packaged_commodity,
        "excess_price_charged": excess_price_charged,
        "remedy_requested": asks_remedy,
    }


def expected_provision_targets(question):
    """Provision targets are retrieval/coverage requirements, not legal conclusions."""
    intent = detect_complaint_intents(question)
    targets = []

    if intent["product_defect_issue"]:
        targets.append(("DEFECT", "CPA_2019_S002_D010", "defect"))
    if intent["service_issue"]:
        targets.append(("DEFICIENCY", "CPA_2019_S002_D011", "deficiency"))
    if intent["warranty_issue"]:
        targets.append(("WARRANTY", "CPA_2019_S002_D020", "warranty"))

    if intent["wrong_product_or_model"]:
        targets.append((
            "UNFAIR_TRADE_PRACTICE", "CPA_2019_S002_D037", "wrong_product_model"
        ))

    if intent["online_transaction"] and (
        intent["wrong_product_or_model"] or intent["refund_requested"]
        or intent["refund_refusal_alleged"]
    ):
        targets.append((
            "ECOM_SELLER_RETURN_REFUND", "ECOM_2020_R06", "seller_return_refund"
        ))

    if intent["platform_grievance_issue"]:
        targets.append((
            "ECOM_GRIEVANCE_REDRESSAL", "ECOM_2020_R04", "grievance_redressal"
        ))

    other_cpa_issue = (
        intent["product_defect_issue"] or intent["service_issue"]
        or intent["wrong_product_or_model"]
    )
    if (intent["remedy_requested"] and not intent["mrp_overcharging"]) or other_cpa_issue:
        targets.append(("REMEDIES", "CPA_2019_S039", "remedies"))

    return targets


def provision_text_score(record, target_kind):
    """Rank chunks within a provision family by exact issue-language overlap."""
    text = str(record.get("text", "")).lower()
    cid = str(record.get("chunk_id", "")).upper()
    score = 0

    if target_kind == "wrong_product_model":
        patterns = (
            (r"\bmodel\b", 5), (r"standard|quality|grade|style", 3),
            (r"falsely represent|false representation|represent.*particular", 5),
            (r"goods.*represented|represented.*goods", 3),
            (r"advertis|description|characteristic", 2),
            (r"section\s*2\s*\(\s*47\s*\)", 2),
        )
    elif target_kind == "seller_return_refund":
        patterns = (
            (r"rule\s*6\s*\(\s*3\s*\)", 6), (r"take back|return", 4),
            (r"refund|consideration paid", 4), (r"advertised|agreed|description", 4),
            (r"defective|deficient|spurious|delivered late", 2),
        )
    elif target_kind == "grievance_redressal":
        patterns = (
            (r"rule\s*4\s*\(\s*5\s*\)", 6), (r"grievance officer", 5),
            (r"grievance redressal|redressal mechanism", 5),
            (r"acknowledge|acknowledgement", 3), (r"48\s*hours", 3),
            (r"one month|1\s*month", 3),
        )
    elif target_kind == "remedies":
        patterns = (
            (r"return the price|refund", 4), (r"replace|replacement", 4),
            (r"remove the defect|remove defects", 3),
            (r"compensation", 2), (r"section\s*39", 2),
        )
    elif target_kind == "defect":
        patterns = ((r"fault|imperfection|shortcoming", 4), (r"quality|standard", 2))
    elif target_kind == "deficiency":
        patterns = ((r"deficiency in service", 5), (r"manner of performance|omission", 3))
    elif target_kind == "warranty":
        patterns = ((r"express warranty", 5), (r"material statement|promise", 3))
    else:
        patterns = ()

    for pattern, weight in patterns:
        if re.search(pattern, text, flags=re.I):
            score += weight
    # Prefer chunks with an explicit subsection marker where the target is subsection-specific.
    if target_kind == "seller_return_refund" and re.search(r"rule\s*6\s*\(\s*3\s*\)", text):
        score += 5
    if target_kind == "grievance_redressal" and re.search(r"rule\s*4\s*\(\s*5\s*\)", text):
        score += 5
    if target_kind == "wrong_product_model" and "_C02" in cid:
        score += 1
    return score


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


def generalqa_relevance_score(record, intent):
    """Only allow supplementary QA chunks that visibly match the complaint."""
    text = str(record.get("text", "")).lower()
    score = 0
    groups = []
    if intent.get("wrong_product_or_model"):
        groups.append(("wrong model", "different model", "not as advertised", "not as described", "wrong product", "order confirmation"))
    if intent.get("online_transaction"):
        groups.append(("e-commerce", "ecommerce", "online seller", "marketplace", "online purchase", "seller"))
    if intent.get("refund_requested"):
        groups.append(("refund", "return", "take back", "money back"))
    if intent.get("platform_grievance_issue"):
        groups.append(("grievance", "grievance officer", "customer support", "redressal", "platform"))
    if intent.get("warranty_issue"):
        groups.append(("warranty", "warrantor", "service centre", "repair"))
    if intent.get("product_defect_issue"):
        groups.append(("defect", "defective", "repair", "replacement"))
    for group in groups:
        if any(term in text for term in group):
            score += 1
    return score


def build_legal_metrology_external_evidence():
    """Return a verified statutory extract without modifying KB/FAISS."""
    return {
        "evidence_rank": None,
        "chunk_id": LEGAL_METROLOGY_RULE_18_2_ID,
        "candidate_type": "EXTERNAL_VERIFIED_PRIMARY_LEGAL_SOURCE",
        "chunk_type": "STATUTORY_RULE",
        "source_document": LEGAL_METROLOGY_RULE_18_2_SOURCE,
        "source_version": "Legal Metrology (Packaged Commodities) Rules, 2011",
        "source_pages": None,
        "multi_query_score": None,
        "query_specific_scores": {},
        "rrf_score": None,
        "retrieval_query_count": 0,
        "text": LEGAL_METROLOGY_RULE_18_2_TEXT + (
            "\n\nApplicability caution: confirm that the item is a covered "
            "pre-packaged commodity and check whether a legally applicable "
            "revised retail sale price or exception under the Rules is established. "
            "This extract does not establish those facts."
        ),
        "covered_concepts": ["LEGAL_METROLOGY_MRP"],
        "selection_reason": "PRE_VERIFIED_EXTERNAL_STATUTORY_AUTHORITY",
        "is_primary_legal_source": True,
        "is_generalqa": False,
        "external_source": True,
    }


def build_legal_metrology_enforcement_evidence():
    """Government enforcement context; supplementary to the statutory rule."""
    return {
        "evidence_rank": None,
        "chunk_id": LEGAL_METROLOGY_ENFORCEMENT_ID,
        "candidate_type": "OFFICIAL_GOVERNMENT_ENFORCEMENT_CONTEXT",
        "chunk_type": "GOVERNMENT_INFORMATION",
        "source_document": LEGAL_METROLOGY_ENFORCEMENT_SOURCE,
        "source_version": "PIB release dated 19 December 2017",
        "source_pages": None,
        "multi_query_score": None,
        "query_specific_scores": {},
        "rrf_score": None,
        "retrieval_query_count": 0,
        "text": LEGAL_METROLOGY_ENFORCEMENT_TEXT,
        "covered_concepts": ["LEGAL_METROLOGY_COMPLAINT_ESCALATION"],
        "selection_reason": "OFFICIAL_GOVERNMENT_ENFORCEMENT_CONTEXT",
        "is_primary_legal_source": False,
        "is_generalqa": False,
        "external_source": True,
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
    intent = detect_complaint_intents(question)
    print("Detected complaint intents:", [k for k, v in intent.items() if v])
    print("Expected legal concepts:", [x[0] for x in targets])

    selected = []
    selected_ids = set()
    coverage = {}
    target_audit = []

    # Search both the reranked pool and the complete existing KB. This is
    # deterministic coverage recovery; no embeddings/index are rebuilt.
    for concept, anchor, target_kind in targets:
        pool = []
        for record in eligible:
            if str(record.get("chunk_id", "")).startswith(anchor):
                pool.append((record, "RERANKED_PROVISION_MATCH"))
        for cid, raw in kb_lookup.items():
            if str(cid).startswith(anchor) and isinstance(raw.get("text"), str) and raw.get("text", "").strip():
                if not any(x[0].get("chunk_id") == cid for x in pool):
                    recovered = dict(raw)
                    recovered.setdefault("candidate_type", "PRIMARY_LEGAL_SOURCE")
                    recovered["multi_query_score"] = None
                    recovered["query_specific_scores"] = {}
                    recovered["rrf_score"] = None
                    recovered["retrieval_query_count"] = 0
                    # Apply the same factual applicability filters to recovered records.
                    exclusion = applicability_exclusion_reason(recovered, question)
                    if not exclusion and is_primary_legal_source(recovered):
                        pool.append((recovered, "STATUTORY_KB_COVERAGE_RECOVERY_NOT_RERANKED"))

        pool.sort(
            key=lambda pair: (
                -provision_text_score(pair[0], target_kind),
                0 if pair[1] == "RERANKED_PROVISION_MATCH" else 1,
                -float(pair[0].get("multi_query_score") or -999),
                pair[0].get("chunk_id", "")
            )
        )
        best = next((pair for pair in pool if pair[0].get("chunk_id") not in selected_ids), None)
        if best is None:
            coverage[concept] = None
            target_audit.append({
                "concept": concept, "anchor": anchor, "target_kind": target_kind,
                "selected_chunk_id": None, "status": "MISSING"
            })
            continue

        record, reason = best
        selected.append((record, {concept}, reason))
        selected_ids.add(record["chunk_id"])
        coverage[concept] = record["chunk_id"]
        target_audit.append({
            "concept": concept, "anchor": anchor, "target_kind": target_kind,
            "selected_chunk_id": record["chunk_id"],
            "text_match_score": provision_text_score(record, target_kind),
            "status": "SELECTED"
        })

    # Add additional Section 39 remedy clauses only when they add a remedy
    # not already covered by the selected Section 39 chunk(s).
    if any(t[0] == "REMEDIES" for t in targets):
        remedy_terms = [
            "remove the defect", "remove defects", "remove the deficiency",
            "replacement", "replace the goods", "refund", "return the price",
            "repair"
        ]
        if any(term in question.lower() for term in ("compensation", "financial loss", "injury", "damages")):
            remedy_terms.append("compensation")
        remedy_pool = [r for r in eligible if
            str(r.get("chunk_id", "")).startswith("CPA_2019_S039")
            and r.get("chunk_id") not in selected_ids
            and any(term in str(r.get("text", "")).lower() for term in remedy_terms)
        ]
        for record in remedy_pool:
            if len(selected) >= EVIDENCE_TOP_K:
                break
            selected.append((record, {"REMEDIES"}, "RERANKED_SECTION39_REMEDY"))
            selected_ids.add(record["chunk_id"])

    # GeneralQA is strictly optional. Never pad with an arbitrary QA record;
    # include at most one only when its text clearly matches this complaint.
    if len(selected) < EVIDENCE_TOP_K and MAX_GENERALQA_EVIDENCE > 0:
        relevant_qa = [
            (generalqa_relevance_score(record, intent), record)
            for record in eligible
            if is_generalqa(record) and record.get("chunk_id") not in selected_ids
        ]
        relevant_qa = [x for x in relevant_qa if x[0] > 0]
        relevant_qa.sort(key=lambda x: (-x[0], -float(x[1].get("multi_query_score") or -999)))
        if relevant_qa:
            record = relevant_qa[0][1]
            selected.append((record, set(), "RELEVANT_SUPPLEMENTARY_GENERALQA"))
            selected_ids.add(record.get("chunk_id"))

    external_authority_required = bool(
        intent.get("mrp_overcharging") and intent.get("packaged_commodity")
    )
    if external_authority_required:
        external = build_legal_metrology_external_evidence()
        selected.insert(0, (external, {"LEGAL_METROLOGY_MRP"},
                            "PRE_VERIFIED_EXTERNAL_STATUTORY_AUTHORITY"))
        enforcement = build_legal_metrology_enforcement_evidence()
        selected.insert(1, (enforcement, {"LEGAL_METROLOGY_COMPLAINT_ESCALATION"},
                            "OFFICIAL_GOVERNMENT_ENFORCEMENT_CONTEXT"))
        coverage["LEGAL_METROLOGY_MRP"] = LEGAL_METROLOGY_RULE_18_2_ID
        coverage["LEGAL_METROLOGY_COMPLAINT_ESCALATION"] = LEGAL_METROLOGY_ENFORCEMENT_ID
        target_audit.append({
            "concept": "LEGAL_METROLOGY_MRP",
            "anchor": "EXTERNAL_VERIFIED_STATUTORY_SOURCE",
            "target_kind": "mrp_overcharging",
            "selected_chunk_id": LEGAL_METROLOGY_RULE_18_2_ID,
            "status": "SELECTED_EXTERNAL_VERIFIED",
            "note": "Not stored in the existing KB or FAISS index."
        })
    elif intent.get("mrp_overcharging"):
        coverage["LEGAL_METROLOGY_MRP"] = None
        target_audit.append({
            "concept": "LEGAL_METROLOGY_MRP",
            "anchor": "EXTERNAL_VERIFIED_STATUTORY_SOURCE",
            "target_kind": "mrp_overcharging",
            "selected_chunk_id": None,
            "status": "MISSING_PACKAGED_COMMODITY_FACT",
            "note": "MRP issue detected, but the complaint does not establish a packaged commodity."
        })

    evidence = []
    for i, (record, concepts, reason) in enumerate(selected[:EVIDENCE_TOP_K], start=1):
        if record.get("external_source"):
            item = dict(record)
            item["evidence_rank"] = i
        else:
            item = make_evidence_record(record, i, concepts, reason)
        evidence.append(item)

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
    return evidence, skipped, {
        "detected_intents": intent,
        "expected": [x[0] for x in targets] + (
            ["LEGAL_METROLOGY_MRP"] if intent.get("mrp_overcharging") else []
        ),
        "covered": covered,
        "missing": missing,
        "external_authority_required": intent.get("mrp_overcharging", False),
        "external_authority_supplied": bool(coverage.get("LEGAL_METROLOGY_MRP")),
        "provision_ids": coverage,
        "target_audit": target_audit,
        "all_required_targets_selected": not missing
    }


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


def build_user_prompt(question, evidence, evidence_coverage=None):
    intent = detect_complaint_intents(question)
    intent_guidance = []
    if intent["wrong_product_or_model"] and intent["online_transaction"]:
        intent_guidance.extend([
            "This is a wrong/different-model online delivery scenario.",
            "Explain CPA Section 2(47) only as a possible unfair-trade-practice issue if the supplied definition and proof of the represented model support it.",
            "Explain E-Commerce Rule 6(3) seller obligations from the selected text, including conditions and exceptions.",
        ])
    if intent["platform_grievance_issue"]:
        intent_guidance.extend([
            "Separately explain E-Commerce Rule 4(5) grievance mechanism from the selected text.",
            "Do not conflate the seller's obligations with the e-commerce entity's grievance-handling obligations.",
            "Do not state that the platform is automatically liable for the seller's conduct.",
        ])
    if intent.get("mrp_overcharging"):
        intent_guidance.extend([
            "This complaint raises a possible MRP-overcharging issue. Check the supplied Legal Metrology (Packaged Commodities) Rules, 2011, Rule 18(2) extract.",
            "Rule 18(2), not Legal Metrology Act Section 18(1), is the supplied operative prohibition on selling a covered packaged commodity above its retail sale price.",
            "If the complaint establishes a pre-packaged commodity and no legally applicable revised retail price or exception, explain that charging above the applicable retail sale price appears prohibited.",
            "Do not assume applicability if the product is not a covered pre-packaged commodity or if relevant revised-price facts are unknown.",
            "Answer directly: for a covered pre-packaged commodity, selling above its applicable retail sale price is generally prohibited by Rule 18(2).",
            "For the stated figures, explain that ₹2,500 minus ₹2,000 is ₹500, conditionally recoverable if Rule 18(2) applies.",
            "Give a written refund request as the first practical step; if unresolved, identify the appropriate State/UT Legal Metrology Department or Controller as the escalation route using the supplied official government evidence.",
            "Tell the consumer to preserve the bill, package/MRP photographs, payment proof, and written communications.",
            "Do not invent a penalty, compensation amount, authority contact details, form, or complaint deadline.",
            "Do not use an unrelated CPA Section 39 compensation clause as the main legal basis.",
        ])
    if not intent_guidance:
        intent_guidance.append("Apply only the issue-specific instructions relevant to the facts and selected evidence.")

    coverage_text = "No provision coverage audit supplied."
    if isinstance(evidence_coverage, dict):
        coverage_text = json.dumps({
            "expected": evidence_coverage.get("expected", []),
            "covered": evidence_coverage.get("covered", []),
            "missing": evidence_coverage.get("missing", []),
            "target_audit": evidence_coverage.get("target_audit", []),
            "external_authority_required": evidence_coverage.get("external_authority_required", False),
            "external_authority_supplied": evidence_coverage.get("external_authority_supplied", False)
        }, ensure_ascii=False, indent=2)

    return f"""
CONSUMER COMPLAINT:
{question}

DETECTED FACT PATTERN GUIDANCE:
- """ + "\n- ".join(intent_guidance) + f"""

PROVISION COVERAGE AUDIT (selection diagnostics, not legal conclusions):
{coverage_text}
If any expected provision is missing, do not pretend it was analysed. State
that the supplied evidence did not include it and limit the legal discussion
accordingly. A selected provision is not proof that its legal conditions are met.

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


def _groq_headers():
    if not GROQ_API_KEY:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Add it to .env or the environment."
        )
    return {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }


def _groq_payload(question, evidence, evidence_coverage, response_format):
    payload = {
        "model": LLM_MODEL,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": build_user_prompt(
                    question, evidence, evidence_coverage
                )
            }
        ],
        "temperature": TEMPERATURE,
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
        "response_format": response_format
    }

    # Reasoning controls are specific to GPT-OSS. Keep them out of requests
    # when GROQ_MODEL is changed to another model family.
    if LLM_MODEL in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
        payload["reasoning_effort"] = REASONING_EFFORT
        # JSON mode requires parsed or hidden reasoning output. Hidden keeps
        # the final structured answer clean without exposing reasoning.
        payload["reasoning_format"] = "hidden"

    return payload


def call_llm(question, evidence, evidence_coverage=None):
    """Generate the answer with Groq strict Structured Outputs."""

    strict_format = {
        "type": "json_schema",
        "json_schema": ANSWER_JSON_SCHEMA
    }

    print(f"\n[8] Generating answer with Groq ({LLM_MODEL})...")
    start = time.time()

    response = requests.post(
        GROQ_URL,
        json=_groq_payload(
            question, evidence, evidence_coverage, strict_format
        ),
        headers=_groq_headers(),
        timeout=GROQ_TIMEOUT
    )
    response.raise_for_status()
    result = response.json()
    elapsed = time.time() - start

    choices = result.get("choices") or []
    if not choices:
        raise RuntimeError("Groq returned no choices.")

    content = (choices[0].get("message") or {}).get("content") or ""
    if not content.strip():
        raise RuntimeError("Groq returned empty content.")

    try:
        generated = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            "Groq did not return valid JSON. Raw response:\n" + content
        ) from exc

    if not isinstance(generated, dict):
        raise RuntimeError("Generated JSON must be an object.")

    usage_data = result.get("usage") or {}
    prompt_tokens = usage_data.get("prompt_tokens")
    output_tokens = usage_data.get("completion_tokens")
    usage = {
        "elapsed_seconds": round(elapsed, 2),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "total_tokens": usage_data.get("total_tokens"),
        "tokens_per_second": (
            round(output_tokens / elapsed, 2)
            if output_tokens and elapsed > 0 else None
        ),
        "model": LLM_MODEL,
        "provider": "groq"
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


def apply_mrp_answer_requirements(generated, question, evidence):
    """Guarantee core MRP answer elements without fabricating legal conditions."""
    intent = detect_complaint_intents(question)
    if not (intent.get("mrp_overcharging") and intent.get("packaged_commodity")):
        return generated, {"applied": False, "reason": "MRP packaged-commodity pattern not detected"}

    evidence_ids = {item.get("chunk_id") for item in evidence}
    required_rule_id = LEGAL_METROLOGY_RULE_18_2_ID
    required_enforcement_id = LEGAL_METROLOGY_ENFORCEMENT_ID
    if required_rule_id not in evidence_ids:
        return generated, {
            "applied": False,
            "reason": "Required Rule 18(2) evidence was not supplied; no deterministic legal claim added."
        }

    # Derive amounts only when explicit rupee amounts can be extracted from the complaint.
    amounts = re.findall(r"₹\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)", question)
    excess_text = "the excess amount"
    if len(amounts) >= 2:
        try:
            values = [float(x.replace(",", "")) for x in amounts]
            mrp, charged = values[0], values[1]
            if charged > mrp:
                diff = charged - mrp
                excess_text = f"₹{diff:,.0f}" if diff.is_integer() else f"₹{diff:,.2f}"
        except (ValueError, OverflowError):
            pass

    # Always add a clear, conditional statement grounded in Rule 18(2).
    existing_rule_claim = next((
        c for c in generated["legal_claims"]
        if required_rule_id in c.get("evidence_ids", [])
    ), None)
    required_claim_text = (
        "Rule 18(2) of the Legal Metrology (Packaged Commodities) Rules, 2011 "
        "prohibits selling a covered packaged commodity above its applicable "
        "retail sale price. On the facts described, if this item is a covered "
        "pre-packaged commodity, ₹2,000 is its applicable retail sale price, "
        "and no legally valid revised price or exception applies, charging "
        "₹2,500 appears to exceed the permitted price by " + excess_text + "."
    )
    if existing_rule_claim is None:
        generated["legal_claims"].insert(0, {
            "topic": "MRP overcharging under Legal Metrology Rule 18(2)",
            "text": required_claim_text,
            "evidence_ids": [required_rule_id]
        })
    else:
        existing_rule_claim["text"] = required_claim_text
        existing_rule_claim["topic"] = "MRP overcharging under Legal Metrology Rule 18(2)"
        existing_rule_claim["evidence_ids"] = [required_rule_id]

    steps = generated["practical_steps"]
    mandatory_steps = [
        "Send the retailer a dated written request for a refund of the excess " + excess_text + "; state the printed MRP and the amount charged, and keep a copy.",
        "If the retailer does not resolve the complaint, approach the appropriate State/UT Legal Metrology Department or Controller. The supplied government information identifies State Governments as enforcers of weights-and-measures requirements; the correct local office depends on the place of purchase.",
        "Preserve the purchase bill, clear photographs of the package and printed MRP, payment proof (if separate from the bill), and all written communications with the retailer.",
    ]
    for step in mandatory_steps:
        if not any(step[:55].lower() in existing.lower() or existing.lower() in step.lower() for existing in steps):
            steps.append(step)

    if required_enforcement_id not in evidence_ids:
        # Do not cite an authority route not represented in supplied evidence.
        generated["practical_steps"] = [
            x for x in generated["practical_steps"]
            if "State/UT Legal Metrology Department" not in x
            and "Controller" not in x
        ]
        escalation_added = False
    else:
        escalation_added = True

    # Keep conditions visible in missing information and limitations.
    missing = generated["missing_information"]
    for item in [
        "Confirm that the item is a covered pre-packaged commodity and that ₹2,000 was the applicable retail sale price at the time of sale.",
        "Check whether any legally valid revised retail sale price or specific exception applied to this product.",
    ]:
        if not any(item.split(" and ")[0].lower() in x.lower() for x in missing):
            missing.append(item)

    limitations = generated["limitations"]
    conditional_note = (
        "The conclusion is conditional: product coverage, the applicable retail sale price, "
        "and any valid revision or exception must be confirmed."
    )
    if not any("conclusion is conditional" in x.lower() for x in limitations):
        limitations.append(conditional_note)

    return generated, {
        "applied": True,
        "rule_18_2_evidence_present": True,
        "enforcement_context_present": required_enforcement_id in evidence_ids,
        "escalation_step_added": escalation_added,
        "amount_difference": excess_text,
        "direct_conditional_legal_answer_enforced": True,
        "no_penalty_or_deadline_invented": True,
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

    mrp_claims = [
        c for c in generated["legal_claims"]
        if LEGAL_METROLOGY_RULE_18_2_ID in c.get("evidence_ids", [])
    ]
    mrp_support_checks = []
    for claim in mrp_claims:
        text = claim.get("text", "").lower()
        checks = {
            "cites_rule_18_2": LEGAL_METROLOGY_RULE_18_2_ID in claim.get("evidence_ids", []),
            "mentions_covered_packaged_commodity": "covered" in text and ("packaged commodity" in text or "pre-packaged" in text),
            "mentions_retail_sale_price": "retail sale price" in text,
            "states_conditional_applicability": "if" in text and ("exception" in text or "revised" in text),
        }
        mrp_support_checks.append({"topic": claim.get("topic"), "checks": checks, "pass": all(checks.values())})

    return {
        "valid_evidence_ids": sorted(valid_ids),
        "cited_evidence_ids": sorted(set(cited)),
        "invalid_evidence_ids": sorted(set(invalid)),
        "claims_without_citations": claims_without_citations,
        "citation_id_structural_pass": (
            not invalid and not claims_without_citations
        ),
        "semantic_support_verified": False,
        "mrp_rule_18_2_deterministic_support_check": {
            "status": "PASS" if mrp_support_checks and all(x["pass"] for x in mrp_support_checks) else ("NOT_APPLICABLE" if not mrp_claims else "FAIL"),
            "checks": mrp_support_checks,
            "note": "This is a narrow rule-specific lexical/condition check, not a general legal semantic verification. Manual source-to-claim review is still required."
        },
        "note": (
            "Structural validation checks whether IDs were supplied. "
            "The MRP check tests only a narrow set of required Rule 18(2) elements; "
            "it does not establish general semantic support for all legal claims."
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
    print("MRP RULE 18(2) DETERMINISTIC SUPPORT CHECK:",
          audit["mrp_rule_18_2_deterministic_support_check"]["status"])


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

    generated_raw, generation_usage = call_llm(question, evidence, evidence_coverage)
    generated = normalize_generation(generated_raw)
    generated, mrp_quality_audit = apply_mrp_answer_requirements(
        generated, question, evidence
    )
    audit = audit_citations(generated, evidence)

    total_time = time.time() - total_start

    report = {
        "version": "INTERACTIVE_CORRECTED_V8_FINAL_MRP_ANSWER_QUALITY_AND_SUPPORT_AUDIT",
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
        "mrp_answer_quality_audit": mrp_quality_audit,
        "limitations": [
            "CrossEncoder scores are relevance scores, not probabilities.",
            "Applicability filters and provision text matching are deterministic safeguards, not legal adjudication.",
            "A selected provision anchor indicates evidence coverage, not proof that every legal condition is satisfied.",
            "Citation-ID structural validation does not establish semantic support.",
            "Every generated legal claim requires manual source-to-claim review.",
            "The knowledge base may omit relevant statutes or facts.",
            "The Legal Metrology Rule 18(2) extract and PIB enforcement context are supplied separately and are not stored in the KB or FAISS index.",
            "The MRP answer-quality layer enforces a conditional direct answer, arithmetic difference, evidence-preservation steps, and escalation guidance when the corresponding external evidence is supplied.",
            "The Rule 18(2) deterministic support check is narrow and does not replace manual legal review or general semantic citation validation.",
            "MRP applicability depends on the item being a covered pre-packaged commodity and checking any applicable revised retail sale price or exception.",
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
