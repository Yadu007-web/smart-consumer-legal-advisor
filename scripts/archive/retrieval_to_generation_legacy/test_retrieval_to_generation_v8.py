import json
import sys
from datetime import datetime
from pathlib import Path

# Reuse the unchanged V2 retrieval, ranking, model and Ollama components.
# This V3 experiment changes the evidence-selection strategy only.
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import test_retrieval_to_generation_v2 as base


VERSION = "RETRIEVAL_TO_GENERATION_V8"
OUTPUT_DIR = (
    ROOT / "data/knowledge_base/evaluation/"
    / "retrieval_to_generation_v8"
)
OUTPUT_FILE = OUTPUT_DIR / "retrieval_to_generation_result_v8.json"

EVIDENCE_TOP_K = 8
MAX_GENERALQA_EVIDENCE = 2

# This experiment is for the supplied TV complaint. The transaction channel
# and statutory product-liability harm are not established by the user's facts.
EXCLUDE_CONDITIONAL_FAMILIES = {
    "ECOMMERCE",
    "CDRC_PROCEDURE",
    "PRODUCT_LIABILITY",
}

# Issue slots are selected from the full reranked candidate list (up to 100),
# not merely the first 20. A slot is filled only when a matching retrieved
# record exists; this code does not manufacture or fetch evidence.
ISSUE_PRIORITY = [
    "DEFECT",
    "DEFICIENCY",
    "WARRANTY",
    "COMMISSION_REMEDIES",
    "COMPLAINT",
    "MISLEADING_WARRANTY_REPRESENTATION",
]

ISSUE_MAX_COUNTS = {
    "DEFECT": 1,
    "DEFICIENCY": 1,
    "WARRANTY": 1,
    "COMMISSION_REMEDIES": 3,
    "COMPLAINT": 1,
    "MISLEADING_WARRANTY_REPRESENTATION": 1,
}

def identify_legal_issue(record):
    chunk_id = record.get("chunk_id", "")
    text = record.get("text", "").lower()

    # Core Consumer Protection Act definitions.
    if chunk_id.startswith("CPA_2019_S002_D010"):
        return "DEFECT"
    if chunk_id.startswith("CPA_2019_S002_D011"):
        return "DEFICIENCY"
    if chunk_id.startswith("CPA_2019_S002_D020"):
        return "WARRANTY"
    if chunk_id.startswith("CPA_2019_S002_D006"):
        return "COMPLAINT"
    if chunk_id.startswith("CPA_2019_S002_D047_C04"):
        return "MISLEADING_WARRANTY_REPRESENTATION"

    # Section 39 chunks contain the Commission's findings and remedies.
    if chunk_id.startswith("CPA_2019_S039"):
        return "COMMISSION_REMEDIES"

    # Mark sources that should not be treated as generally applicable here.
    if chunk_id.startswith("ECOM_"):
        return "ECOMMERCE"
    if chunk_id.startswith("CDRC_"):
        return "CDRC_PROCEDURE"
    if (
        chunk_id.startswith("CPA_2019_S084")
        or chunk_id.startswith("CPA_2019_S085")
        or chunk_id.startswith("CPA_2019_S086")
        or chunk_id.startswith("CPA_2019_S087")
        or chunk_id.startswith("CPA_2019_S002_D034")
        or chunk_id.startswith("CPA_2019_S002_D035")
    ):
        return "PRODUCT_LIABILITY"

    return "OTHER"


def evidence_record(record, rank, issue, selection_reason):
    return {
        "evidence_rank": rank,
        "chunk_id": record["chunk_id"],
        "candidate_type": record["candidate_type"],
        "chunk_type": record.get("chunk_type"),
        "source_document": record.get("source_document"),
        "source_version": record.get("source_version"),
        "source_pages": record.get("source_pages"),
        "cross_encoder_score": record["cross_encoder_score"],
        "rrf_score": record["rrf_score"],
        "retrieval_query_count": record["retrieval_query_count"],
        "legal_issue": issue,
        "selection_reason": selection_reason,
        "text": record["text"],
    }


def select_evidence_v3(all_reranked):
    """
    Legal-issue-aware selection for the TV warranty scenario.

    Priority:
      1. Defect definition
      2. Deficiency definition
      3. Express warranty definition
      4. Section 39 remedies (up to three chunks)
      5. Complaint definition
      6. Potentially misleading warranty/repair representation

    E-commerce, CDRC procedure and product-liability chunks are excluded
    from this scenario's evidence because the known facts do not establish
    their applicability. This is a scenario-specific conservative filter,
    not a universal rule for all consumer complaints.
    """
    selected = []
    selected_ids = set()
    skipped = []
    issue_counts = {key: 0 for key in ISSUE_MAX_COUNTS}

    # First select issue-specific statutory sources from the entire reranked
    # pool. CrossEncoder rank is retained for audit, but does not monopolize
    # selection when it has ranked a core provision unusually low.
    for issue in ISSUE_PRIORITY:
        matching = [
            record for record in all_reranked
            if identify_legal_issue(record) == issue
        ]
        matching.sort(
            key=lambda x: (
                -x["cross_encoder_score"],
                x["fusion_rank"],
                x["chunk_id"],
            )
        )

        for record in matching:
            if len(selected) >= EVIDENCE_TOP_K:
                break
            if issue_counts[issue] >= ISSUE_MAX_COUNTS[issue]:
                break
            if record["chunk_id"] in selected_ids:
                continue

            selected.append(
                (record, issue, "LEGAL_ISSUE_COVERAGE_PRIORITY")
            )
            selected_ids.add(record["chunk_id"])
            issue_counts[issue] += 1

    # Fill remaining slots with other eligible primary legal sources first,
    # then a maximum of two GeneralQA supporting records.
    generalqa_count = sum(
        r["candidate_type"] == "SUPPORTING_GUIDANCE_CANDIDATE"
        for r, _, _ in selected
    )

    for record in all_reranked:
        if len(selected) >= EVIDENCE_TOP_K:
            break

        chunk_id = record["chunk_id"]
        if chunk_id in selected_ids:
            continue

        issue = identify_legal_issue(record)

        if issue in EXCLUDE_CONDITIONAL_FAMILIES:
            skipped.append({
                "chunk_id": chunk_id,
                "reason": f"SCENARIO_APPLICABILITY_NOT_ESTABLISHED:{issue}",
            })
            continue

        if record["candidate_type"] == "SUPPORTING_GUIDANCE_CANDIDATE":
            if generalqa_count >= MAX_GENERALQA_EVIDENCE:
                skipped.append({
                    "chunk_id": chunk_id,
                    "reason": "GENERALQA_SELECTION_LIMIT",
                })
                continue
            generalqa_count += 1
            reason = "SUPPORTING_GUIDANCE_FILL"
        elif record["candidate_type"] == "PRIMARY_LEGAL_SOURCE":
            reason = "OTHER_PRIMARY_SOURCE_FILL"
        else:
            skipped.append({
                "chunk_id": chunk_id,
                "reason": "NON_PRIMARY_NON_GENERALQA_SOURCE",
            })
            continue

        selected.append((record, issue, reason))
        selected_ids.add(chunk_id)

    # Record any conditional candidates encountered in the pool, including
    # those that did not reach the fill stage because the evidence set filled.
    already_skipped = {x["chunk_id"] for x in skipped}
    for record in all_reranked:
        issue = identify_legal_issue(record)
        if (
            issue in EXCLUDE_CONDITIONAL_FAMILIES
            and record["chunk_id"] not in already_skipped
        ):
            skipped.append({
                "chunk_id": record["chunk_id"],
                "reason": f"SCENARIO_APPLICABILITY_NOT_ESTABLISHED:{issue}",
            })
            already_skipped.add(record["chunk_id"])

    evidence = [
        evidence_record(record, index, issue, reason)
        for index, (record, issue, reason) in enumerate(selected, start=1)
    ]

    selection_audit = {
        "strategy": "LEGAL_ISSUE_AWARE_SCENARIO_SPECIFIC_V1",
        "candidate_pool_size": len(all_reranked),
        "selected_count": len(evidence),
        "issue_counts": issue_counts,
        "selected_issue_coverage": [
            item["legal_issue"] for item in evidence
        ],
        "excluded_conditional_families": sorted(
            EXCLUDE_CONDITIONAL_FAMILIES
        ),
        "selection_warning": (
            "Selection priorities are scenario-specific and do not prove "
            "that a provision applies to the consumer's facts. Human legal "
            "review remains necessary."
        ),
    }
    return evidence, skipped, selection_audit



# ============================================================
# V6 STRUCTURED CLAIM GENERATION
# ============================================================

SYSTEM_PROMPT_V8 = """
You are a careful Indian consumer-law information assistant.
Return ONLY one valid JSON object, without Markdown fences.

Schema:
{
  "practical_steps": [{"text": "practical recommendation"}],
  "legal_claims": [
    {"text": "one concise legal proposition",
     "evidence_ids": ["EXACT_CHUNK_ID"],
     "topic": "defect|deficiency|warranty|commission_remedy"}
  ],
  "missing_information": ["specific missing fact"]
}

Core rules:
- Use only the known facts and supplied evidence.
- Every legal claim must cite one or more exact evidence IDs copied verbatim
  from the supplied evidence. Never invent or modify IDs.
- If the evidence does not directly support a proposition, omit that proposition.
- Practical steps and missing information must not contain legal citations.
- Do not discuss product liability, e-commerce, CDRC procedure, misleading
  representations, corrective advertisements, punitive damages, filing deadlines,
  or notice periods in this scenario.
- Do not infer that the company is the manufacturer, seller, or service provider.
- Do not assume the TV was bought online or offline.
- Do not assume the warranty terms, cause of the display problem, date the defect
  first arose, or that a formal warranty claim has already been rejected.

Legal precision:
- A display malfunction may amount to a defect in goods under Section 2(10),
  depending on the applicable quality, standard, contract, or representation.
  Do not state that a statutory defect is conclusively established from the
  malfunction alone.
- A deficiency in service under Section 2(11) requires a shortcoming in the
  relevant service. The company's failure to return calls, by itself, does not
  establish deficiency. Do not state that it does.
- Refer to express warranty under Section 2(20) only conditionally: the actual
  warranty or promise and its terms have not been supplied.
- A consumer complaint under Section 2(6) is a statutory complaint by a
  complainant alleging one or more grounds specified in that definition.
  Do not confuse an ordinary service request to the company with a complaint
  filed before a Consumer Commission.
- Section 39 remedies are orders a District Commission may make when the
  statutory conditions are satisfied; they are not automatic entitlements.
- Clause 39(1)(a) concerns removal of a defect pointed out by an appropriate
  laboratory under the statutory process. Do not describe this as a general
  requirement that ordinary repairs must be performed by a laboratory.
- Clause 39(1)(b) concerns replacement with new goods free from defect.
- Clause 39(1)(c) concerns return of the price or charges paid, with interest
  as the Commission may decide.
- Clause 39(1)(d) concerns compensation for loss or injury suffered due to the
  negligence of the opposite party; do not reduce or expand the statutory
  wording beyond the supplied evidence.
- Clause 39(1)(f) concerns removal of defects in goods or deficiencies in services.
- Attribute each remedy only to the evidence chunk that actually contains it.
- Do not list every possible Section 39 remedy. Include only remedies relevant
  to the described defect/warranty scenario and accurately supported by the
  supplied chunk.

Practical guidance:
- Recommend sending a written warranty/service request promptly, before the
  stated warranty expiry, to the appropriate company contact and seller where
  relevant. This is prudent practical advice, not a statutory deadline or
  compulsory legal notice.
- Ask the user to retain the invoice, warranty document/terms, TV model and
  serial number, photos/videos of the display problem, dates of calls, call
  records, emails, service-request numbers, and proof of the written request.
- Suggest asking for a written acknowledgement and service reference number.
- Do not promise that warranty coverage will be accepted or automatically
  extended.
- If the company remains unresponsive, explain that the user can consider
  escalating through the company's formal grievance/customer-care channel and
  then seeking consumer-complaint guidance, without inventing a mandatory
  escalation sequence or deadline.
- Keep the answer concise, practical, and in simple English.
- Missing information should be limited to facts that materially affect the
  warranty/defect assessment, such as the exact warranty terms, seller/company
  identity and whether a written claim has already been submitted.
"""

def build_user_prompt_v8(query, evidence_text, evidence_ids):
    return f"""
QUESTION:
{query}

KNOWN FACTS (do not add assumptions):
- The user bought a TV last year.
- The TV display is not working properly.
- The warranty is expected to expire next month.
- The company is not returning the user's calls.

Do not assume the purchase channel, warranty wording, defect cause, responsible
business entity, or whether a formal written claim has already been made.

ALLOWED EVIDENCE IDS (copy exactly):
{json.dumps(evidence_ids, ensure_ascii=False)}

SUPPLIED EVIDENCE:
{evidence_text}

Return the JSON object in the required schema. Include only legal claims directly
supported by a supplied chunk. Include only Section 39 remedies whose exact
wording appears in the corresponding supplied chunk.
"""

def call_ollama_v8(query, evidence):
    import time
    import urllib.request
    import urllib.error

    evidence_text = base.format_evidence(evidence)
    allowed_ids = [item["chunk_id"] for item in evidence]
    payload = {
        "model": base.LLM_MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_V8},
            {"role": "user", "content": build_user_prompt_v8(query, evidence_text, allowed_ids)},
        ],
        "options": {
            "temperature": 0,
            "num_ctx": base.NUM_CTX,
            "num_predict": base.NUM_PREDICT,
        },
    }
    request = urllib.request.Request(
        base.OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    print("\\nGenerating V8 structured grounded answer with local Ollama...")
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise RuntimeError(f"Ollama connection failed: {error}") from error

    elapsed = time.time() - started
    raw = result.get("message", {}).get("content", "")
    if not raw.strip():
        raise RuntimeError("Ollama returned empty structured content.")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"V8 output was not valid JSON: {error}") from error

    if not isinstance(parsed, dict):
        raise RuntimeError("V8 JSON root must be an object.")
    for key in ("practical_steps", "legal_claims", "missing_information"):
        if not isinstance(parsed.get(key), list):
            raise RuntimeError(f"V8 JSON field '{key}' must be a list.")

    return {
        "structured_output": parsed,
        "raw_model_output": raw,
        "elapsed_seconds": round(elapsed, 2),
        "output_tokens": result.get("eval_count", 0),
        "model": base.LLM_MODEL,
        "prompt_version": "V8_TARGETED_LEGAL_PRECISION_EXACT_IDS",
    }

def validate_and_render_v8(structured, evidence):
    allowed = {item["chunk_id"] for item in evidence}
    rows, rendered, invalid_ids, malformed = [], [], [], []

    for i, claim in enumerate(structured["legal_claims"], start=1):
        if not isinstance(claim, dict):
            malformed.append(i)
            continue
        claim_text = str(claim.get("text", "")).strip()
        ids = claim.get("evidence_ids", [])
        if not claim_text or not isinstance(ids, list) or not ids:
            malformed.append(i)
            continue
        ids = [str(x).strip() for x in ids]
        bad = [cid for cid in ids if cid not in allowed]
        invalid_ids.extend(bad)
        accepted = bool(ids) and not bad
        rows.append({
            "claim_number": i,
            "text": claim_text,
            "topic": claim.get("topic", "unspecified"),
            "evidence_ids": ids,
            "invalid_evidence_ids": bad,
            "accepted": accepted,
            "semantic_support_verified": False,
        })
        if accepted:
            rendered.append("- " + claim_text + " " + " ".join(f"[{cid}]" for cid in ids))

    practical = [
        "- " + str(x.get("text", "")).strip()
        for x in structured["practical_steps"]
        if isinstance(x, dict) and str(x.get("text", "")).strip()
    ]
    missing = ["- " + str(x).strip() for x in structured["missing_information"] if str(x).strip()]

    answer = ["## What to do now"]
    answer.extend(practical or ["- Submit a written warranty/service request promptly and retain proof."])
    answer += ["", "## Relevant legal context"]
    answer.extend(rendered or ["- The supplied evidence did not support a legal proposition that could safely be stated."])
    answer += ["", "## Information still needed"]
    answer.extend(missing)

    audit = {
        "audit_type": "STRUCTURED_CLAIM_ID_VALIDATION",
        "claim_count": len(rows),
        "accepted_claim_count": sum(r["accepted"] for r in rows),
        "rejected_claim_count": sum(not r["accepted"] for r in rows),
        "invalid_evidence_ids": sorted(set(invalid_ids)),
        "malformed_claim_numbers": malformed,
        "claim_rows": rows,
        "structural_pass": not malformed and not invalid_ids and all(r["accepted"] for r in rows),
        "semantic_support_verified": False,
        "warning": "Exact ID validation does not establish semantic support. Human source-to-claim review remains necessary.",
    }
    return "\\n".join(answer), audit


def main():
    print("=" * 76)
    print("RETRIEVAL-TO-GENERATION V8 — TARGETED LEGAL PRECISION")
    print("=" * 76)
    print("\nOriginal question:\n", base.QUERY)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\n[1] Loading knowledge base...")
    kb_lookup = base.load_knowledge_base()
    print("Eligible KB records:", len(kb_lookup))

    print("\n[2] Loading FAISS index and row mapping...")
    faiss_index = base.faiss.read_index(str(base.FAISS_INDEX_PATH))
    mapping_data = base.load_json(base.FAISS_MAPPING_PATH)
    mapping_records = base.extract_mapping_records(mapping_data)
    mapping = [item["chunk_id"] for item in mapping_records]

    if faiss_index.ntotal != len(mapping):
        raise ValueError(
            f"FAISS vectors: {faiss_index.ntotal}; mapping: {len(mapping)}"
        )
    if faiss_index.d != 384:
        raise ValueError(f"Unexpected FAISS dimension: {faiss_index.d}")
    for chunk_id in mapping:
        if chunk_id not in kb_lookup:
            raise ValueError(f"FAISS mapping ID missing from KB: {chunk_id}")

    print("FAISS vectors:", faiss_index.ntotal)
    print("FAISS dimension:", faiss_index.d)
    print("FAISS mapping integrity: PASS")

    print("\n[3] Building BM25 corpus...")
    corpus_ids = mapping
    tokenized_corpus = [
        base.tokenize(kb_lookup[chunk_id]["text"])
        for chunk_id in corpus_ids
    ]
    bm25 = base.BM25Okapi(tokenized_corpus)
    print("BM25 documents:", len(tokenized_corpus))

    print("\n[4] Loading embedding model...")
    embedding_model = base.SentenceTransformer(
        base.EMBEDDING_MODEL, device="cpu"
    )
    embedding_model.max_seq_length = base.EMBEDDING_MAX_LENGTH
    print("Embedding model loaded; max sequence length:",
          embedding_model.max_seq_length)

    print("\n[5] Multi-query hybrid retrieval...")
    fused, query_reports = base.retrieve_candidates(
        base.EXPANDED_QUERIES,
        embedding_model,
        faiss_index,
        mapping,
        bm25,
        corpus_ids,
    )
    print("Total unique fused candidates:", len(fused))

    print("\n[6] Loading CrossEncoder...")
    cross_encoder = base.CrossEncoder(
        base.CROSS_ENCODER_MODEL,
        max_length=base.CROSS_ENCODER_MAX_LENGTH,
        device=base.CROSS_ENCODER_DEVICE,
    )

    print("\n[7] CrossEncoder reranking...")
    _, all_reranked, excluded = base.rerank_candidates(
        base.QUERY, fused, kb_lookup, cross_encoder
    )
    print("Reranked candidates:", len(all_reranked))
    print("\nTop 20 CrossEncoder results:")
    for item in all_reranked[:20]:
        print(
            item["rerank_rank"], item["chunk_id"],
            "score:", round(item["cross_encoder_score"], 4),
            "|", item["candidate_type"],
        )

    print("\n[8] Reusing V3 legal-issue-aware evidence selection...")
    evidence, selection_skipped, selection_audit = select_evidence_v3(
        all_reranked
    )
    for item in evidence:
        print(
            item["evidence_rank"],
            item["chunk_id"],
            "| issue:", item["legal_issue"],
            "| reason:", item["selection_reason"],
        )

    primary_count = sum(
        item["candidate_type"] == "PRIMARY_LEGAL_SOURCE"
        for item in evidence
    )
    generalqa_count = sum(
        item["candidate_type"] == "SUPPORTING_GUIDANCE_CANDIDATE"
        for item in evidence
    )

    if not evidence or primary_count == 0:
        raise RuntimeError(
            "No primary legal evidence selected. Generation stopped."
        )

    print("\\n[9] Structured grounded generation...")
    generation = call_ollama_v8(base.QUERY, evidence)
    answer, claim_audit = validate_and_render_v8(
        generation["structured_output"], evidence
    )

    print("\\n[10] Structured evidence-ID validation...")
    print("Structured claims:", claim_audit["claim_count"])
    print("Accepted claims:", claim_audit["accepted_claim_count"])
    print("Rejected claims:", claim_audit["rejected_claim_count"])
    print("Invalid evidence IDs:", claim_audit["invalid_evidence_ids"])
    print("Structural validation:", claim_audit["structural_pass"])
    print("Semantic support verified:", claim_audit["semantic_support_verified"])

    result = {
        "version": VERSION,
        "baseline_version": "V6",
        "retrieval_pipeline_changed": False,
        "evidence_selection_changed": False,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "query": base.QUERY,
        "expanded_queries": query_reports,
        "configuration": {
            "embedding_model": base.EMBEDDING_MODEL,
            "embedding_max_length": base.EMBEDDING_MAX_LENGTH,
            "cross_encoder_model": base.CROSS_ENCODER_MODEL,
            "cross_encoder_max_length": base.CROSS_ENCODER_MAX_LENGTH,
            "llm_model": base.LLM_MODEL,
            "faiss_top_k_per_query": base.FAISS_TOP_K_PER_QUERY,
            "bm25_top_k_per_query": base.BM25_TOP_K_PER_QUERY,
            "rrf_k": base.RRF_K,
            "max_candidates": base.MAX_CANDIDATES,
            "rerank_pool_size": len(all_reranked),
            "evidence_top_k": EVIDENCE_TOP_K,
            "max_generalqa_evidence": MAX_GENERALQA_EVIDENCE,
            "query_weights": base.QUERY_WEIGHTS,
            "evidence_selection_strategy":
                "LEGAL_ISSUE_AWARE_SCENARIO_SPECIFIC_V1",
        },
        "retrieval": {
            "fused_candidate_count": len(fused),
            "fused_candidates": fused,
            "reranked_results": all_reranked[:base.RERANK_TOP_K],
            "all_reranked_candidates": all_reranked,
            "excluded_candidates": excluded,
            "evaluation_status": "PRELIMINARY_NOT_HUMAN_VERIFIED",
        },
        "evidence_selection": {
            "selected_evidence_ids": [
                item["chunk_id"] for item in evidence
            ],
            "primary_legal_source_count": primary_count,
            "generalqa_source_count": generalqa_count,
            "selection_skipped": selection_skipped,
            "selection_audit": selection_audit,
            "evidence": evidence,
        },
        "generation": generation,
        "answer": answer,
        "claim_validation_audit": claim_audit,
        "claim_level_citation_audit": claim_audit,
        "limitations": [
            "V8 retains V6 retrieval, reranking and evidence selection; only generation instructions and answer rendering changed.",
            "Scenario-specific exclusions must not be generalized to other queries.",
            "Selected provisions are not automatically applicable to the facts.",
            "CrossEncoder scores are not calibrated probabilities.",
            "Retrieval relevance has not been human verified.",
            "Citation ID validity and citation presence do not prove semantic support.",
            "The claim-level audit is structural only; it cannot verify legal meaning.",
            "V8 is a prompt-only generation experiment; retrieval and evidence selection are unchanged from V6.",
            "Prompt constraints reduce risk but do not guarantee legal accuracy.",
            "The generated answer requires independent legal-content review.",
            "This experiment does not establish production readiness.",
        ],
        "original_kb_modified": False,
        "original_faiss_index_modified": False,
        "v2_script_modified": False,
        "v3_script_modified": False,
        "v4_script_modified": False,
        "v5_script_modified": False,
        "v6_script_modified": False,
    }

    base.save_json(OUTPUT_FILE, result)

    print("\n" + "=" * 76)
    print("GENERATED ANSWER")
    print("=" * 76)
    print(answer)
    print("\n" + "=" * 76)
    print("FINAL REPORT")
    print("=" * 76)
    print("Fused candidates:", len(fused))
    print("Reranked candidates:", len(all_reranked))
    print("Selected evidence:", len(evidence))
    print("Primary legal sources:", primary_count)
    print("GeneralQA sources:", generalqa_count)
    print("Generation time:", generation["elapsed_seconds"])
    print("Output tokens:", generation["output_tokens"])
    print("Structural validation:", claim_audit["structural_pass"])
    print("Claim-level structural audit:", claim_audit["structural_pass"])
    print("Saved result:", OUTPUT_FILE)
    print("V2, V3, V4 and V5 scripts, KB and FAISS index were not modified.")
    print("=" * 76)


if __name__ == "__main__":
    main()
