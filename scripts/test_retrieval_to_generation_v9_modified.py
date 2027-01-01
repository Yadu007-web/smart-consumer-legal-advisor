import json
import sys
from datetime import datetime
from pathlib import Path

# Reuse the unchanged V2 retrieval, ranking, model and Ollama components.
# Modified V9 preserves the hybrid retrieval/reranking pipeline while making
# two narrow, scenario-specific evidence-selection and generation corrections.
ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import test_retrieval_to_generation_v2 as base


VERSION = "RETRIEVAL_TO_GENERATION_V9_MODIFIED"
OUTPUT_DIR = (
    ROOT / "data/knowledge_base/evaluation/"
    / "retrieval_to_generation_v9_modified"
)
OUTPUT_FILE = OUTPUT_DIR / "retrieval_to_generation_result_v9_modified.json"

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
]

ISSUE_MAX_COUNTS = {
    "DEFECT": 1,
    "DEFICIENCY": 1,
    "WARRANTY": 1,
    "COMMISSION_REMEDIES": 3,
    "COMPLAINT": 1,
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
        "strategy": "LEGAL_ISSUE_AWARE_SCENARIO_SPECIFIC_V2_NO_UNSUPPORTED_MISLEADING_REPRESENTATION",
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

SYSTEM_PROMPT_V9 = """
You are a careful Indian consumer-law information assistant.
Return ONLY one valid JSON object, without Markdown fences.

Schema:
{
  "practical_steps": [{"text": "practical recommendation"}],
  (A plain string is also accepted for each practical_steps item.)
  "legal_claims": [
    {"text": "one concise legal proposition",
     "evidence_ids": ["EXACT_CHUNK_ID"],
     "topic": "defect|deficiency|warranty|commission_remedy|complaint"}
  ],
  "missing_information": ["specific missing fact"]
}

NON-NEGOTIABLE GROUNDING:
- Use only the known facts and supplied evidence.
- Every legal claim must cite one or more exact evidence IDs copied verbatim
  from the supplied evidence. Never invent, shorten, expand, or modify an ID.
- Cite only the chunk(s) that directly support that particular claim.
- If a proposition is not directly supported by the supplied text, omit it.
- Do not cite a source merely because it concerns the same broad topic.
- Practical steps and missing-information items must not contain legal citations.
- Do not invent section numbers, clauses, deadlines, notice periods, procedures,
  warranty terms, facts, or legal outcomes.
- Do not imply that citation-ID validation proves the legal claim is correct.

KNOWN FACTS AND LIMITS:
- The user bought a TV last year.
- The TV display is not working properly.
- The warranty is expected to expire next month.
- The company is not returning the user's calls.
- The purchase channel, exact warranty terms, cause of the display problem,
  identity/role of the company, and status of any written claim are unknown.
- Do not infer that the company is the manufacturer, seller, or service provider.
- Do not assume that the TV was bought online or offline.
- Do not assume that the company has refused a valid warranty claim.

LEGAL PRECISION:
1. DEFECT — Section 2(10):
   A display malfunction may amount to a defect depending on whether it is a
   fault, imperfection or shortcoming in the quality, quantity, potency, purity
   or standard required to be maintained by or under law, contract, or the
   trader's representation. Do not conclude that a statutory defect is proven
   solely from the user's short description.

2. DEFICIENCY — Section 2(11):
   Explain the statutory concept only if the supplied Section 2(11) text directly
   supports the explanation. A company's failure to return calls, by itself,
   does not establish deficiency. Do not describe it as a proven deficiency.
   If mentioning this issue, state that more facts about the relevant service,
   request, obligation and response are needed.

3. EXPRESS WARRANTY — Section 2(20):
   Do not state or imply that an express warranty has been established merely
   because the user says the TV is under warranty. Explain that an express
   warranty depends on a material statement, affirmation, promise or
   description relating to the product, as reflected in the supplied statutory
   text. The actual warranty document and terms have not been provided. State
   that those documents must be examined to identify the promises, coverage,
   exclusions and expiry date. Do not conclude that a particular promise
   applies or that the company breached it.

4. CONSUMER COMPLAINT — Section 2(6):
   Do not confuse an ordinary service request to a company with a complaint
   before a Consumer Commission. Use the Section 2(6) chunk only if its actual
   supplied text directly supports a useful, accurate proposition. Otherwise
   omit a separate claim about this definition.

5. SECTION 39 REMEDIES:
   These are orders a District Commission may make when the statutory
   conditions are satisfied; they are not automatic entitlements.
   - Clause 39(1)(a) concerns removal of a defect pointed out by an appropriate
     laboratory under the statutory process. Do not suggest ordinary repair
     must be performed by a laboratory.
   - Clause 39(1)(b) concerns replacement with new goods of similar description
     that are free from defect.
   - Clause 39(1)(c) concerns return of the price or charges paid, with such
     interest as the Commission may decide.
   - Clause 39(1)(d) concerns compensation for loss or injury due to negligence
     of the opposite party. State it only if the supplied chunk supports it.
   - Clause 39(1)(f) concerns removal of defects in goods or deficiencies in
     services.
   Attribute each remedy only to the chunk containing that remedy. Do not
   combine clauses or attach a citation to a remedy absent from that chunk.
   Include only remedies relevant to the described issue and supported by the
   exact supplied text.

6. EXCLUSIONS FOR THIS QUERY:
   Do not discuss product liability, e-commerce, CDRC procedure, Section 2(47),
   misleading warranty/repair representations, corrective advertisements,
   punitive damages, filing deadlines, or notice periods. The facts supplied
   contain no specific representation by the company about warranty coverage,
   repair, maintenance or service. Unanswered calls alone do not establish a
   misleading representation under Section 2(47), so do not raise that
   provision or imply that such a representation occurred.

PRACTICAL GUIDANCE:
- Recommend submitting a written warranty/service request promptly, before the
  stated warranty expiry. Explain this is prudent practical advice, not a
  statutory deadline or compulsory legal notice.
- Suggest sending it through an appropriate official customer-care/service
  channel and, where relevant, the seller. Do not assume which entity is
  legally responsible.
- Ask for a written acknowledgement, service reference number, inspection/
  repair appointment, and a written response on warranty coverage.
- Preserve the purchase invoice, warranty document and terms, TV model and
  serial number, photos/videos showing the display issue, dates of calls,
  call logs, emails/messages, service-request numbers, and proof of the
  written request.
- If there is no response, the user may consider the company's formal
  grievance/customer-care channel and then seek consumer-complaint guidance.
  Do not present a particular escalation sequence as legally mandatory.
- Do not promise warranty acceptance, repair, replacement, refund, or
  automatic extension of the warranty.

MISSING INFORMATION:
- Keep this list short and limited to facts that materially affect next steps:
  the exact warranty terms/expiry date, the seller and relevant company/service
  contact, whether a written warranty/service request has already been made,
  and any response or service report.
- Do not ask about product safety, injury, statutory product-liability harm,
  or whether a Consumer Commission complaint has already been filed unless
  those matters become relevant to a later question.

STYLE:
- Use simple English and concise, actionable wording.
- Separate practical recommendations from legal propositions.
- Do not state that the user has already established a legal violation.
- If evidence is insufficient, say so rather than filling gaps with assumptions.
"""

def build_user_prompt_v9(query, evidence_text, evidence_ids):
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

Return the JSON object in the required schema.
For each legal claim, copy only exact allowed evidence IDs that directly support
that claim. Do not infer legal violations from unanswered calls. Do not discuss Section
2(47) or misleading warranty/repair representations: no specific company
representation is stated in the facts, and unanswered calls alone do not
establish one. Do not include product-liability, e-commerce, or procedural
material. Do not state that an express warranty exists as an established
fact; the actual warranty document and terms must be examined to identify
its promises, coverage, exclusions and expiry. If Section 2(6) does not
add a useful proposition from its supplied text, omit it. Include Section 39
remedies only when the cited chunk contains the specific remedy. Give practical
steps separately, without citations, and keep missing information relevant.
"""

def call_ollama_v9(query, evidence):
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
            {"role": "system", "content": SYSTEM_PROMPT_V9},
            {"role": "user", "content": build_user_prompt_v9(query, evidence_text, allowed_ids)},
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
    print("\\nGenerating V9 structured grounded answer with local Ollama...")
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
        raise RuntimeError(f"V9 output was not valid JSON: {error}") from error

    if not isinstance(parsed, dict):
        raise RuntimeError("V9 JSON root must be an object.")
    for key in ("practical_steps", "legal_claims", "missing_information"):
        if not isinstance(parsed.get(key), list):
            raise RuntimeError(f"V9 JSON field '{key}' must be a list.")
    # Small local models may return practical_steps as plain strings even
    # though the requested schema uses {"text": ...} objects. Normalize that
    # harmless representation difference instead of aborting the run.
    normalized_practical = []
    for index, item in enumerate(parsed["practical_steps"], start=1):
        if isinstance(item, str):
            normalized_practical.append({"text": item})
        elif isinstance(item, dict):
            normalized_practical.append(item)
        else:
            raise RuntimeError(
                f"V9 practical_steps item {index} must be a string or object."
            )
    parsed["practical_steps"] = normalized_practical

    normalized_missing = []
    for index, item in enumerate(parsed["missing_information"], start=1):
        if isinstance(item, str):
            normalized_missing.append(item)
        elif isinstance(item, dict) and isinstance(item.get("text"), str):
            normalized_missing.append(item["text"])
        else:
            raise RuntimeError(
                f"V9 missing_information item {index} must be a string "
                "or an object containing string field 'text'."
            )
    parsed["missing_information"] = normalized_missing

    if any(not isinstance(item, dict) for item in parsed["legal_claims"]):
        raise RuntimeError("V9 legal_claims must contain JSON objects.")

    return {
        "structured_output": parsed,
        "raw_model_output": raw,
        "elapsed_seconds": round(elapsed, 2),
        "output_tokens": result.get("eval_count", 0),
        "model": base.LLM_MODEL,
        "prompt_version": "V9_MODIFIED_NO_UNSUPPORTED_S2_47_AND_CONDITIONAL_EXPRESS_WARRANTY",
    }

def validate_and_render_v9(structured, evidence):
    allowed = {item["chunk_id"] for item in evidence}
    rows, rendered, invalid_ids, malformed = [], [], [], []

    for i, claim in enumerate(structured["legal_claims"], start=1):
        if not isinstance(claim, dict):
            malformed.append(i)
            continue
        claim_text = str(claim.get("text", "")).strip()
        ids = claim.get("evidence_ids", [])
        if (
            not claim_text
            or not isinstance(ids, list)
            or not ids
            or any(not isinstance(x, str) or not x.strip() for x in ids)
        ):
            malformed.append(i)
            continue
        ids = [x.strip() for x in ids]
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
    return "\n".join(answer), audit


def main():
    print("=" * 76)
    print("RETRIEVAL-TO-GENERATION V9 MODIFIED — TARGETED LEGAL PRECISION")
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

    print("\n[9] Structured grounded generation...")
    generation = call_ollama_v9(base.QUERY, evidence)
    answer, claim_audit = validate_and_render_v9(
        generation["structured_output"], evidence
    )

    print("\n[10] Structured evidence-ID validation...")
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
        "evidence_selection_changed": True,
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
                "LEGAL_ISSUE_AWARE_SCENARIO_SPECIFIC_V2_NO_UNSUPPORTED_MISLEADING_REPRESENTATION",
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
            "Modified V9 retains the V8/V9 retrieval and reranking pipeline; evidence selection and generation guidance were narrowly corrected for this TV scenario.",
            "Scenario-specific exclusions must not be generalized to other queries.",
            "Selected provisions are not automatically applicable to the facts.",
            "CrossEncoder scores are not calibrated probabilities.",
            "Retrieval relevance has not been human verified.",
            "Citation ID validity and citation presence do not prove semantic support.",
            "The claim-level audit is structural only; it cannot verify legal meaning.",
            "Modified V9 changes scenario-specific evidence selection by removing the unsupported Section 2(47) misleading-representation slot; retrieval and reranking remain unchanged." ,
            "Practical-step strings are normalized to text objects when the local model returns that equivalent JSON form.",
            "Section 2(47) is intentionally excluded for this TV scenario because no specific company representation is stated; this exclusion must not be generalized to other complaints.",
            "Express-warranty applicability cannot be determined without examining the actual warranty document and terms.",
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
        "v8_script_modified": False,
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
    print("Original V9, V2-V8 scripts, KB, embeddings and FAISS index were not modified.")
    print("=" * 76)


if __name__ == "__main__":
    main()
