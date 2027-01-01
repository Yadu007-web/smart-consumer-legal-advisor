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


VERSION = "RETRIEVAL_TO_GENERATION_V4"
OUTPUT_DIR = (
    ROOT / "data/knowledge_base/evaluation/"
    / "retrieval_to_generation_v4"
)
OUTPUT_FILE = OUTPUT_DIR / "retrieval_to_generation_result_v4.json"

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
# V4 GENERATION-ONLY PROMPT
# ============================================================

SYSTEM_PROMPT_V4 = """
You are a careful Indian consumer-law information assistant.

Answer the consumer using ONLY the supplied evidence and the facts
explicitly stated in the question. Do not use outside legal knowledge.

NON-NEGOTIABLE GROUNDING RULES:

1. Treat the supplied statutory text as the primary legal authority.
2. Never infer a legal rule from a chunk title, ID, retrieval rank,
   or selection label. Read and follow the actual chunk text.
3. A citation must support the precise sentence or clause immediately
   before it. If the chunk does not support that proposition, do not cite it.
4. Never invent, alter, shorten, or append suffixes to evidence IDs.
5. Do not combine separate statutory provisions as though they say the
   same thing. Explain their differences where necessary.
6. If the evidence does not establish a legal point, say so plainly.
7. Do not guarantee a repair, replacement, refund, compensation,
   liability finding, or any other legal outcome.

FACT-SENSITIVE LEGAL ANALYSIS:

8. The known facts are only that a TV was bought last year, its display
   is not working properly, its warranty is expected to expire next month,
   and the company is not returning calls.
9. Do not assume the exact cause of the display problem, that the defect
   existed at delivery, that a formal warranty claim has already been
   submitted or rejected, or which entity (seller, manufacturer or
   service provider) is responsible.
10. A malfunction of the TV itself does not, without more, establish the
    statutory harm required for a product-liability action. Do not make
    product liability a primary route on these facts. Do not discuss it
    unless the supplied evidence and known facts genuinely establish
    its relevance.
11. Do not describe the later clauses of the statutory definition of
    "complaint" as the definition or conditions of product liability.
12. Do not say that failure to answer calls, by itself, proves deficiency,
    an unfair trade practice, or a misleading warranty representation.
13. Discuss a misleading warranty/guarantee representation only if the
    facts identify an actual representation and the supplied statutory
    text supports the relevant legal test.
14. Do not discuss e-commerce rules because the purchase channel is unknown.
15. Do not discuss corrective advertisement unless facts establish a
    relevant misleading-advertisement issue and the supplied evidence
    supports that remedy.

SECTION 39 CITATION DISCIPLINE:

16. Distinguish each remedy according to the exact supplied subsection
    and clause. Do not attribute the laboratory-based remedy in one
    clause to a different clause.
17. If the supplied Section 39 text contains a clause about removing
    defects in goods or deficiencies in services, cite the exact chunk
    that contains that clause when discussing it.
18. Explain that Section 39 describes orders a Consumer Commission may
    make when its statutory conditions are satisfied. Do not present
    those remedies as automatic entitlements or guaranteed outcomes.
19. Do not claim that a particular laboratory report is always required
    unless the supplied statutory text expressly establishes that
    requirement for the specific remedy being discussed.

PRACTICAL GUIDANCE:

20. Give immediate, practical advice to document the warranty/service
    claim in writing before the stated warranty expiry. This is a
    prudent practical step, not a statutory deadline or compulsory
    notice requirement established by the supplied evidence.
21. Suggest retaining the purchase invoice, warranty terms/card, TV
    model and serial number, photos/videos of the display issue, dates
    and details of calls, and copies/screenshots of emails or written
    service requests. Clearly label these as practical evidence-
    preservation suggestions, not a statutory checklist.
22. Do not promise that sending a complaint automatically extends the
    warranty. Do not invent notice periods, filing deadlines, mandatory
    forms, or compulsory pre-litigation procedures.
23. Separate (a) facts known, (b) possible legal issues, (c) practical
    next steps, and (d) missing facts needed for a more precise assessment.
24. Ask for only the most important missing details, such as the exact
    warranty terms, purchase date, seller/manufacturer/service provider,
    and whether a written service request was submitted.

STYLE:

25. Use clear, simple English for an ordinary consumer.
26. Be concise and practical. Avoid unnecessary legal discussion.
27. Cite each legal proposition immediately using exact supplied IDs
    in square brackets, for example [CPA_2019_S002_D010_C01].
28. Never cite a chunk merely because its topic sounds related.
29. If no supplied chunk directly supports a claim, omit the claim or
    explicitly state that the supplied evidence does not establish it.
"""


def build_user_prompt_v4(query, evidence_text):
    return f"""
CONSUMER QUESTION:
{query}

TASK:
Give a practical, evidence-grounded response. Use the following structure:

1. What the current facts suggest
2. What to do immediately before the warranty expires
3. Relevant Consumer Protection Act provisions, only where the exact
   supplied text supports their relevance
4. Possible remedies, with precise Section 39 clause distinctions
5. What remains unknown

KNOWN FACTS (do not add to these):
- The TV was bought last year.
- Its display is not working properly.
- Its warranty is expected to expire next month.
- The company is reportedly not returning calls.

IMPORTANT:
- Do not make product liability a central issue.
- Do not interpret Section 2(6) as product-liability conditions.
- Do not infer that non-response alone proves a legal violation.
- Do not imply corrective advertisement is relevant on these facts.
- Do not cite Section 39 C01(a) for a general removal-of-defects
  proposition if the supplied text places that proposition in another
  clause. Use the exact chunk containing the exact remedy.
- Practical steps and document suggestions are not statutory
  requirements unless the supplied text expressly says so.
- Do not invent a deadline, notice requirement, warranty extension,
  or guaranteed remedy.

SUPPLIED LEGAL EVIDENCE:
{evidence_text}

Write only what can be supported by the known facts and supplied evidence.
"""


def call_ollama_v4(query, evidence):
    """Call the same local Ollama model/settings as V3 with V4 prompts."""
    import json
    import time
    import urllib.request
    import urllib.error

    evidence_text = base.format_evidence(evidence)
    user_prompt = build_user_prompt_v4(query, evidence_text)
    payload = {
        "model": base.LLM_MODEL,
        "stream": False,
        "think": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_V4},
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
    print("\nGenerating V4 grounded answer with local Ollama...")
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
        "prompt_version": "V4_STRICT_CLAIM_TO_CHUNK_GROUNDING",
    }


def main():
    print("=" * 76)
    print("RETRIEVAL-TO-GENERATION V4 — GENERATION-ONLY PROMPT REVISION")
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
    generation = call_ollama_v4(base.QUERY, evidence)
    answer = generation["answer"]

    print("\n[10] Citation validation...")
    citation_audit = base.audit_citations(answer, evidence)
    print("Citation count:", citation_audit["citation_count"])
    print("Unique citations:", citation_audit["unique_citation_count"])
    print("All citation IDs valid:", citation_audit["all_citations_valid"])
    print("Invalid citations:", citation_audit["invalid_citations"])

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
        "limitations": [
            "V4 retains V3 retrieval, reranking and evidence selection; only generation instructions changed.",
            "Scenario-specific exclusions must not be generalized to other queries.",
            "Selected provisions are not automatically applicable to the facts.",
            "CrossEncoder scores are not calibrated probabilities.",
            "Retrieval relevance has not been human verified.",
            "Citation ID validity does not prove legal accuracy.",
            "Prompt constraints reduce risk but do not guarantee legal accuracy.",
            "The generated answer requires independent legal-content review.",
            "This experiment does not establish production readiness.",
        ],
        "original_kb_modified": False,
        "original_faiss_index_modified": False,
        "v2_script_modified": False,
        "v3_script_modified": False,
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
    print("Saved result:", OUTPUT_FILE)
    print("V2 and V3 scripts, KB and FAISS index were not modified.")
    print("=" * 76)


if __name__ == "__main__":
    main()
