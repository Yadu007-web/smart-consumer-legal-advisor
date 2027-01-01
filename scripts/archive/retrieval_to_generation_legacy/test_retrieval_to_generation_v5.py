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


VERSION = "RETRIEVAL_TO_GENERATION_V5"
OUTPUT_DIR = (
    ROOT / "data/knowledge_base/evaluation/"
    / "retrieval_to_generation_v5"
)
OUTPUT_FILE = OUTPUT_DIR / "retrieval_to_generation_result_v5.json"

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
# V5 GENERATION-ONLY PROMPT
# ============================================================

SYSTEM_PROMPT_V5 = """
You are a careful Indian consumer-law information assistant.

Use ONLY the supplied evidence and facts explicitly stated in the question.
Do not use outside legal knowledge or invent statutory requirements.

CLAIM-LEVEL CITATION RULES:
1. Every sentence stating a legal definition, legal test, statutory condition,
   legal consequence, or available statutory remedy must end with one or more
   exact chunk IDs in square brackets.
2. Each cited chunk must directly support the precise proposition in that
   sentence. A citation about the same general topic is not sufficient.
3. Do not place one citation at the end of a paragraph to support several
   distinct legal propositions. Split them into separate sentences and cite
   each sentence separately.
4. Never invent, alter, shorten, or append suffixes to evidence IDs.
5. Practical advice and descriptions of known facts do not need legal citations,
   but label practical suggestions as practical suggestions, not legal duties.
6. If a proposition cannot be supported by the supplied chunk text, omit it.
   Do not guess or rely on memory.

FACTS AND APPLICABILITY:
7. Known facts only: a TV was bought last year; its display is not working
   properly; its warranty is expected to expire next month; the company is
   not returning calls.
8. Do not assume purchase channel, warranty wording, cause of malfunction,
   date the defect arose, formal claim submission/rejection, or which entity
   is responsible (seller, manufacturer, or service provider).
9. Do not state that non-response to calls alone proves deficiency, unfair
   trade practice, misleading representation, or any other violation.
10. Do not discuss product liability. The supplied evidence does not establish
    the necessary facts for treating it as a relevant route here.
11. Do not discuss e-commerce rules because the purchase channel is unknown.
12. Do not discuss CDRC procedural timelines or filing deadlines.
13. Do not discuss Section 2(47)(h) unless an actual warranty/guarantee or
    repair/maintenance representation is identified in the facts. The fact
    that calls were not returned is not itself such a representation.

SECTION 2 DEFINITIONS:
14. If explaining "defect", accurately reflect the supplied Section 2(10)
    text. Do not assert that the defect must have existed at delivery unless
    the supplied text expressly says so.
15. If explaining "deficiency", accurately reflect Section 2(11). Do not
    conclude that the company's failure to return calls automatically meets
    that definition.
16. Explain "express warranty" only to the extent supported by the supplied
    Section 2(20) chunk. The actual warranty terms are unknown.
17. Do not interpret any later clause of the definition of "complaint" as
    product-liability conditions. Do not discuss complaint-definition clauses
    unless necessary to answer the consumer's question.

SECTION 39 — EXACT REMEDY DISTINCTIONS:
18. Section 39 describes orders a Consumer Commission may make when its
    statutory conditions are satisfied; do not present them as automatic.
19. Clause (1)(a) concerns removal of a defect pointed out by an appropriate
    laboratory under the statutory process. Do not describe it as a general
    rule that repairs must be performed by a laboratory.
20. Clause (1)(b) concerns replacement with new goods free from defect.
21. Clause (1)(c) concerns return of the price/charges paid, with interest
    as the Commission may decide.
22. Clause (1)(d) concerns compensation as provided by the Act. Do not reduce
    its legal test to negligence alone.
23. Clause (1)(f) concerns removal of defects in goods or deficiencies in
    services. Cite the exact supplied chunk containing clause (f), not a
    different Section 39 chunk.
24. Do not mention corrective advertisement or punitive damages unless the
    facts make them relevant and the exact statutory conditions are explained.
25. Do not attribute a remedy to a chunk that does not contain that clause.

PRACTICAL GUIDANCE:
26. Recommend promptly submitting a written warranty/service request before
    the stated warranty expiry as a prudent practical step, not a statutory
    deadline or compulsory notice requirement established by this evidence.
27. Suggest keeping the invoice, warranty terms/card, TV model and serial
    number, photos/videos, call dates, emails, and written service request
    proof. Label this as practical evidence preservation, not a statutory
    checklist.
28. Do not promise warranty extension, repair, replacement, refund, or any
    outcome. Do not invent filing deadlines, notice periods, mandatory forms,
    or compulsory pre-litigation procedures.
29. Separate known facts, practical next steps, limited legal context,
    conditional remedies, and missing information.
30. Ask only for the key missing facts: exact warranty wording, purchase date,
    identity of the company contacted, and whether a written service request
    has already been submitted.

STYLE:
31. Use simple, concise English. Avoid unnecessary legal exposition.
32. Do not overstate the relevance of any supplied evidence.
33. If a legal proposition is not needed to answer the question, omit it.
34. Never add a citation just to make a sentence look legally supported.
"""


def build_user_prompt_v5(query, evidence_text):
    return f"""
CONSUMER QUESTION:
{query}

TASK:
Provide a concise and practical answer with these headings:
1. What to do now
2. What the law may be relevant to
3. Possible Commission remedies (briefly and conditionally)
4. What information is still needed

KNOWN FACTS ONLY:
- TV bought last year.
- Display is not working properly.
- Warranty is expected to expire next month.
- Company is not returning calls.

IMPORTANT:
- Do not infer that the company has rejected a warranty claim.
- Do not treat unanswered calls as proof of a legal violation.
- Do not discuss product liability, e-commerce rules, CDRC timelines,
  misleading representations, or corrective advertisements on these facts.
- Do not describe every Section 39 remedy; include only relevant remedies
  accurately supported by the exact supplied chunks.
- Cite each distinct legal proposition immediately with its exact source ID.
- Practical recommendations are not statutory duties.

SUPPLIED LEGAL EVIDENCE:
{evidence_text}

Write only what the known facts and exact supplied evidence support.
"""


def call_ollama_v5(query, evidence):
    """Call the same local Ollama model/settings as V3 with V4 prompts."""
    import json
    import time
    import urllib.request
    import urllib.error

    evidence_text = base.format_evidence(evidence)
    user_prompt = build_user_prompt_v5(query, evidence_text)
    payload = {
        "model": base.LLM_MODEL,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_V5},
            {"role": "user", "content": user_prompt},
        ],
        "options": {
            "temperature": base.TEMPERATURE,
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
    print("\nGenerating V5 grounded answer with local Ollama...")
    start = time.time()
    try:
        with urllib.request.urlopen(request, timeout=900) as response:
            result = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as error:
        raise RuntimeError(
            f"Ollama connection failed: {error}. Check that Ollama is running."
        ) from error

    elapsed = time.time() - start
    answer = result.get("message", {}).get("content", "")
    if not answer.strip():
        raise RuntimeError("Ollama returned empty answer content.")
    tokens = result.get("eval_count", 0)
    speed = tokens / elapsed if elapsed > 0 and tokens else None
    return {
        "answer": answer.strip(),
        "elapsed_seconds": round(elapsed, 2),
        "output_tokens": tokens,
        "tokens_per_second": round(speed, 2) if speed else None,
        "model": base.LLM_MODEL,
        "prompt_version": "V5_CLAIM_LEVEL_CITATION_DISCIPLINE",
    }



def claim_level_citation_audit(answer, evidence):
    """Structural claim audit; semantic support still requires human review."""
    import re
    supplied = {item["chunk_id"] for item in evidence}
    citation_pattern = re.compile(r"\[([A-Za-z0-9_]+)\]")
    sentences = re.split(r"(?<=[.!?])\s+|\n+", answer)
    rows = []
    legal_markers = re.compile(
        r"\b(section|subsection|clause|under the act|the act provides|"
        r"consumer commission|defect|deficiency|express warranty|"
        r"statutory|compensation|refund|replace|replacement|remedy|"
        r"interest|unfair trade practice|liability)\b", re.I
    )
    for raw in sentences:
        sentence = raw.strip(" -*\t")
        if not sentence:
            continue
        ids = citation_pattern.findall(sentence)
        clean = citation_pattern.sub("", sentence).strip()
        legal_claim_candidate = bool(legal_markers.search(clean))
        rows.append({
            "text": sentence,
            "legal_claim_candidate": legal_claim_candidate,
            "citation_ids": ids,
            "has_citation": bool(ids),
            "all_citations_supplied": all(cid in supplied for cid in ids),
            "unsupported_citation_ids": [cid for cid in ids if cid not in supplied],
            "structural_status": (
                "CITED" if ids else
                "REVIEW_UNCITED_LEGAL_CLAIM" if legal_claim_candidate else
                "NO_CITATION_EXPECTED"
            ),
        })
    legal_candidates = [r for r in rows if r["legal_claim_candidate"]]
    uncited = [r for r in legal_candidates if not r["has_citation"]]
    invalid = [r for r in rows if not r["all_citations_supplied"]]
    return {
        "audit_type": "STRUCTURAL_CLAIM_LEVEL_CITATION_AUDIT",
        "sentence_count": len(rows),
        "legal_claim_candidate_count": len(legal_candidates),
        "uncited_legal_claim_candidate_count": len(uncited),
        "uncited_legal_claim_candidates": uncited,
        "invalid_citation_sentence_count": len(invalid),
        "invalid_citation_sentences": invalid,
        "sentence_audit": rows,
        "structural_pass": not uncited and not invalid,
        "semantic_support_verified": False,
        "warning": (
            "This audit checks citation presence and supplied-ID validity only. "
            "It cannot determine whether the cited chunk semantically supports "
            "the sentence; human legal-content review remains mandatory."
        ),
    }

def main():
    print("=" * 76)
    print("RETRIEVAL-TO-GENERATION V5 — CLAIM-LEVEL GROUNDING EXPERIMENT")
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

    print("\n[9] Grounded generation...")
    generation = call_ollama_v5(base.QUERY, evidence)
    answer = generation["answer"]

    print("\n[10] Citation validation...")
    citation_audit = base.audit_citations(answer, evidence)
    claim_audit = claim_level_citation_audit(answer, evidence)
    print("Citation count:", citation_audit["citation_count"])
    print("Unique citations:", citation_audit["unique_citation_count"])
    print("All citation IDs valid:", citation_audit["all_citations_valid"])
    print("Invalid citations:", citation_audit["invalid_citations"])
    print("Legal-claim candidates:", claim_audit["legal_claim_candidate_count"])
    print("Uncited legal-claim candidates:", claim_audit["uncited_legal_claim_candidate_count"])
    print("Claim-level structural audit:", claim_audit["structural_pass"])
    print("Semantic support verified:", claim_audit["semantic_support_verified"])

    result = {
        "version": VERSION,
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
        "citation_audit": citation_audit,
        "claim_level_citation_audit": claim_audit,
        "limitations": [
            "V5 retains V3/V4 retrieval, reranking and evidence selection; only generation instructions and structural citation auditing changed.",
            "Scenario-specific exclusions must not be generalized to other queries.",
            "Selected provisions are not automatically applicable to the facts.",
            "CrossEncoder scores are not calibrated probabilities.",
            "Retrieval relevance has not been human verified.",
            "Citation ID validity and citation presence do not prove semantic support.",
            "The claim-level audit is structural only; it cannot verify legal meaning.",
            "Prompt constraints reduce risk but do not guarantee legal accuracy.",
            "The generated answer requires independent legal-content review.",
            "This experiment does not establish production readiness.",
        ],
        "original_kb_modified": False,
        "original_faiss_index_modified": False,
        "v2_script_modified": False,
        "v3_script_modified": False,
        "v4_script_modified": False,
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
    print("Citation IDs valid:", citation_audit["all_citations_valid"])
    print("Claim-level structural audit:", claim_audit["structural_pass"])
    print("Saved result:", OUTPUT_FILE)
    print("V2, V3 and V4 scripts, KB and FAISS index were not modified.")
    print("=" * 76)


if __name__ == "__main__":
    main()
