"""
RETRIEVAL-TO-GENERATION V7
Issue-driven retrieval + quote-grounded claim drafting + claim verification.

Experimental only. Exact quote and LLM verification are safeguards, not proof
of legal correctness. Review the generated output before relying on it.
"""

import json
import sys
import time
import urllib.request
from pathlib import Path
from collections import defaultdict

import numpy as np
import test_retrieval_to_generation_v2 as base


VERSION = "V7"
PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "retrieval_to_generation_v7"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ANALYSE_SYSTEM = """You are an issue-spotting assistant for Indian consumer-law questions.
Return valid JSON only:
{
  "facts": ["..."],
  "unknowns": ["..."],
  "issues": ["..."]
}
Rules:
- facts must contain only facts expressly stated by the user. Do not infer.
- unknowns must contain only missing facts that could materially change the answer.
- issues must contain 1 to 4 distinct, concise legal search queries.
- Include ordinary defect, deficiency, warranty, complaint/remedy issues when relevant.
- Do not assume an e-commerce purchase, statutory product-liability harm, or a particular
  responsible party unless the user says so.
- Do not answer the legal question in this stage.
"""

DRAFT_SYSTEM = """You are drafting a cautious Indian consumer-law explanation from supplied evidence.
Return valid JSON only:
{
  "practical_steps": ["..."],
  "claims": [
    {
      "text": "...",
      "evidence_id": "exact supplied ID",
      "quote": "an exact, continuous quotation copied from that evidence"
    }
  ]
}
Rules:
- Use only the supplied facts and evidence for legal claims.
- Each legal claim must have exactly one supplied evidence_id and an exact quotation
  of at least 20 characters from that evidence.
- The quotation must directly support the whole claim, not merely mention its topic.
- Do not combine different statutory provisions into one claim.
- Use conditional wording where facts or legal applicability are uncertain.
- Never invent section numbers, rules, deadlines, procedures, remedies, or legal tests.
- Do not infer that unanswered calls alone establish deficiency in service.
- Do not assume an express warranty exists unless the supplied facts establish a promise.
- Do not treat a defect in the product itself as product-liability harm.
- Practical steps must be clearly practical suggestions, not described as statutory duties.
- Do not state that a formal notice, laboratory report, or court filing is required unless
  the supplied evidence establishes that requirement.
- Omit irrelevant provisions. If evidence is insufficient, return fewer claims.
"""

VERIFY_SYSTEM = """You are a cautious legal-evidence auditor for an Indian consumer-law assistant.
Check the proposed claim against ONLY the supplied user facts and source text.
Return valid JSON only:
{
  "supported": true,
  "overstated": false,
  "applicable": true,
  "reason": "brief explanation"
}
Definitions:
- supported=true only if the source text directly supports every material part of the claim.
- overstated=true if the claim is broader, more certain, or adds a legal conclusion not
  established by the source and facts.
- applicable=true only if the facts supplied establish the conditions needed to apply
  the provision. If a necessary condition is unknown, use false.
- A quotation appearing in the source is not, by itself, proof that the claim is supported.
- Do not infer facts, statutory conditions, or legal consequences.
- When uncertain, fail closed: supported=false, overstated=true, applicable=false.
"""

def ask_json(system_prompt, data, stage):
    payload = {
        "model": base.LLM_MODEL,
        "stream": False,
        "think": False,
        "format": "json",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)}
        ],
        "options": {
            "temperature": 0,
            "num_ctx": base.NUM_CTX,
            "num_predict": base.NUM_PREDICT,
        },
    }
    request = urllib.request.Request(
        base.OLLAMA_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=900) as response:
        result = json.load(response)

    if result.get("done_reason") == "length":
        raise RuntimeError(
            f"{stage}: model output was truncated. Increase NUM_PREDICT."
        )
    content = result.get("message", {}).get("content", "")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"{stage}: model did not return valid JSON. Content: {content[:1000]}"
        ) from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"{stage}: expected a JSON object.")
    return parsed


def normalize_text(value):
    return " ".join(str(value).lower().split())


def get_record_id(record):
    if not isinstance(record, dict):
        return None
    return (
        record.get("chunk_id")
        or record.get("id")
        or record.get("record_id")
    )


def build_kb_lookup(knowledge_base):
    """Support either list-of-records or dict-of-records KB structures."""
    lookup = {}
    if isinstance(knowledge_base, dict):
        # A single record or a mapping of IDs to records.
        if get_record_id(knowledge_base):
            records = [knowledge_base]
        else:
            records = list(knowledge_base.values())
    elif isinstance(knowledge_base, list):
        records = knowledge_base
    else:
        raise TypeError(
            f"Unsupported knowledge-base type: {type(knowledge_base).__name__}"
        )

    for record in records:
        if not isinstance(record, dict):
            continue
        cid = get_record_id(record)
        if cid:
            lookup[str(cid)] = record

    if not lookup:
        raise RuntimeError("Could not build chunk-ID lookup from the knowledge base.")
    return lookup


def get_record_text(record):
    if not isinstance(record, dict):
        return ""
    for key in ("text", "chunk_text", "content", "page_content"):
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return ""


def validate_analysis(analysis, question):
    facts = analysis.get("facts", [])
    unknowns = analysis.get("unknowns", [])
    issues = analysis.get("issues", [])

    if not isinstance(facts, list):
        facts = []
    if not isinstance(unknowns, list):
        unknowns = []
    if not isinstance(issues, list):
        issues = []

    facts = [str(x).strip() for x in facts if str(x).strip()]
    unknowns = [str(x).strip() for x in unknowns if str(x).strip()]
    issues = [str(x).strip() for x in issues if str(x).strip()][:4]

    if not issues:
        issues = [question]
    return facts, unknowns, issues


def retrieve_issue_evidence(
    issues, ids, kb_lookup, index, bm25, embedder, reranker
):
    """
    Retrieve independently for each issue, then merge exact chunk IDs.
    RRF is performed within each issue. Cross-encoder scores are not probabilities.
    """
    selected = {}
    diagnostics = []

    for issue_number, query in enumerate(issues, 1):
        vector = embedder.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        dense_rows = index.search(
            np.asarray(vector, dtype="float32"), 20
        )[1][0]
        sparse_rows = np.argsort(
            bm25.get_scores(base.tokenize(query))
        )[::-1][:20]

        fused_scores = defaultdict(float)
        for ranking in (dense_rows, sparse_rows):
            for rank, row in enumerate(ranking, 1):
                row = int(row)
                if row >= 0 and row < len(ids):
                    fused_scores[ids[row]] += 1.0 / (60 + rank)

        candidate_ids = sorted(
            fused_scores, key=fused_scores.get, reverse=True
        )[:30]
        candidate_ids = [
            cid for cid in candidate_ids
            if cid in kb_lookup and get_record_text(kb_lookup[cid])
        ]
        if not candidate_ids:
            diagnostics.append({
                "issue": query,
                "candidate_count": 0,
                "reranked": [],
            })
            continue

        pairs = [
            (query, get_record_text(kb_lookup[cid]))
            for cid in candidate_ids
        ]
        scores = reranker.predict(pairs)
        ranked = sorted(
            zip(candidate_ids, [float(x) for x in scores]),
            key=lambda item: item[1],
            reverse=True,
        )

        # Two evidence chunks per issue, deduplicated across issues.
        issue_top = ranked[:2]
        for cid, score in issue_top:
            if cid not in selected:
                selected[cid] = {
                    "chunk_id": cid,
                    "text": get_record_text(kb_lookup[cid]),
                    "issue_queries": [query],
                    "reranker_scores": [score],
                }
            else:
                selected[cid]["issue_queries"].append(query)
                selected[cid]["reranker_scores"].append(score)

        diagnostics.append({
            "issue": query,
            "candidate_count": len(candidate_ids),
            "reranked": [
                {"chunk_id": cid, "cross_encoder_score": score}
                for cid, score in ranked[:10]
            ],
        })

    return selected, diagnostics


def validate_draft_claim(claim, evidence):
    if not isinstance(claim, dict):
        return False, "claim is not an object"

    cid = claim.get("evidence_id")
    text = str(claim.get("text", "")).strip()
    quote = str(claim.get("quote", "")).strip()

    if not text:
        return False, "claim text is empty"
    if cid not in evidence:
        return False, "evidence ID was not supplied"
    if len(normalize_text(quote)) < 20:
        return False, "quotation is shorter than 20 characters"
    if normalize_text(quote) not in normalize_text(evidence[cid]["text"]):
        return False, "quotation does not exactly match supplied evidence"
    return True, ""


def main(question):
    if not question.strip():
        raise ValueError("A non-empty consumer question is required.")

    start_time = time.time()
    print("=" * 72)
    print("RETRIEVAL-TO-GENERATION V7")
    print("=" * 72)
    print("\nLoading knowledge base and retrieval components...")

    knowledge_base = base.load_knowledge_base()
    kb_lookup = build_kb_lookup(knowledge_base)

    mapping_records = base.extract_mapping_records(
        base.load_json(base.FAISS_MAPPING_PATH)
    )
    ids = [record["chunk_id"] for record in mapping_records]
    if len(ids) != len(set(ids)):
        raise RuntimeError("FAISS mapping contains duplicate chunk IDs.")

    missing = [cid for cid in ids if cid not in kb_lookup]
    if missing:
        raise RuntimeError(
            f"{len(missing)} FAISS IDs are missing from the KB. "
            f"Examples: {missing[:5]}"
        )

    index = base.faiss.read_index(str(base.FAISS_INDEX_PATH))
    if index.ntotal != len(ids):
        raise RuntimeError(
            f"FAISS index rows ({index.ntotal}) do not match mapping ({len(ids)})."
        )

    bm25 = base.BM25Okapi([
        base.tokenize(get_record_text(kb_lookup[cid])) for cid in ids
    ])
    embedder = base.SentenceTransformer(
        base.EMBEDDING_MODEL, device="cpu"
    )
    embedder.max_seq_length = base.EMBEDDING_MAX_LENGTH
    reranker = base.CrossEncoder(
        base.CROSS_ENCODER_MODEL,
        max_length=base.CROSS_ENCODER_MAX_LENGTH,
        device=base.CROSS_ENCODER_DEVICE,
    )

    print(f"Knowledge-base records: {len(kb_lookup)}")
    print(f"FAISS vectors: {index.ntotal}")
    print("\n[STAGE 1] Analysing facts, unknowns, and legal issues...")
    analysis = ask_json(
        ANALYSE_SYSTEM, {"question": question}, "Analysis"
    )
    facts, unknowns, issues = validate_analysis(analysis, question)

    print("Facts:", len(facts))
    print("Unknowns:", len(unknowns))
    print("Search issues:", len(issues))
    for number, issue in enumerate(issues, 1):
        print(f"  {number}. {issue}")

    print("\n[STAGE 2] Retrieving evidence for each issue...")
    evidence, retrieval_diagnostics = retrieve_issue_evidence(
        issues, ids, kb_lookup, index, bm25, embedder, reranker
    )
    print(f"Unique evidence chunks selected: {len(evidence)}")

    evidence_for_model = {
        cid: record["text"] for cid, record in evidence.items()
    }
    print("\n[STAGE 3] Drafting quote-grounded claims...")
    draft = ask_json(
        DRAFT_SYSTEM,
        {
            "question": question,
            "facts": facts,
            "unknowns": unknowns,
            "evidence": evidence_for_model,
        },
        "Draft",
    )

    claims = draft.get("claims", [])
    if not isinstance(claims, list):
        claims = []

    accepted = []
    rejected = []
    verification_log = []

    print("\n[STAGE 4] Checking quotations and verifying claims...")
    for claim in claims:
        valid, reason = validate_draft_claim(claim, evidence)
        if not valid:
            rejected.append({"claim": claim, "reason": reason})
            verification_log.append({
                "claim": claim,
                "quote_check": False,
                "verification": None,
                "decision": "REJECTED",
                "reason": reason,
            })
            continue

        cid = claim["evidence_id"]
        check = ask_json(
            VERIFY_SYSTEM,
            {
                "claim": claim["text"],
                "facts": facts,
                "source": evidence[cid]["text"],
            },
            "Claim verification",
        )

        supported = check.get("supported") is True
        not_overstated = check.get("overstated") is False
        applicable = check.get("applicable") is True

        passed = supported and not_overstated and applicable
        log_item = {
            "claim": claim,
            "quote_check": True,
            "verification": check,
            "decision": "ACCEPTED" if passed else "REJECTED",
            "reason": check.get("reason", ""),
        }
        verification_log.append(log_item)

        if passed:
            accepted.append(claim)
        else:
            rejected.append({
                "claim": claim,
                "reason": check.get("reason", "Verification criteria not met."),
                "verification": check,
            })

    practical_steps = draft.get("practical_steps", [])
    if not isinstance(practical_steps, list):
        practical_steps = []
    practical_steps = [
        str(item).strip() for item in practical_steps if str(item).strip()
    ]

    result = {
        "version": VERSION,
        "question": question,
        "analysis": {
            "facts": facts,
            "unknowns": unknowns,
            "issues": issues,
        },
        "retrieval": {
            "evidence_count": len(evidence),
            "evidence": [
                {
                    "chunk_id": cid,
                    "issue_queries": item["issue_queries"],
                    "reranker_scores": item["reranker_scores"],
                    "text": item["text"],
                }
                for cid, item in evidence.items()
            ],
            "diagnostics": retrieval_diagnostics,
        },
        "generation": {
            "practical_steps": practical_steps,
            "draft_claim_count": len(claims),
            "accepted_claims": accepted,
            "rejected_claims": rejected,
            "verification_log": verification_log,
        },
        "audit": {
            "quote_checks_passed_for_accepted_claims": all(
                item["quote_check"]
                for item in verification_log
                if item["decision"] == "ACCEPTED"
            ),
            "accepted_claim_count": len(accepted),
            "rejected_claim_count": len(rejected),
            "semantic_support_verified": False,
            "llm_verification_is_not_independent_legal_review": True,
            "production_ready": False,
        },
        "runtime_seconds": round(time.time() - start_time, 2),
    }

    output_path = OUTPUT_DIR / "retrieval_to_generation_result_v7.json"
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)

    print("\n" + "=" * 72)
    print("V7 RESULT")
    print("=" * 72)
    print("\n## Practical steps")
    if practical_steps:
        for item in practical_steps:
            print(f"- {item}")
    else:
        print("- No practical steps passed through generation.")

    print("\n## Relevant legal context")
    if accepted:
        for claim in accepted:
            print(f"- {claim['text']} [{claim['evidence_id']}]")
            print(f"  Source quotation: {claim['quote']}")
    else:
        print("- No claim passed all verification checks.")

    print("\n## Information still needed")
    if unknowns:
        for item in unknowns:
            print(f"- {item}")
    else:
        print("- No additional information was identified.")

    print(f"\nAccepted claims: {len(accepted)}")
    print(f"Rejected claims: {len(rejected)}")
    print(f"Runtime: {result['runtime_seconds']} seconds")
    print(f"\nSaved: {output_path}")
    print("\nIMPORTANT: V7's LLM verification is not proof of legal correctness.")
    print("Manual legal-content review remains necessary.")


if __name__ == "__main__":
    question = " ".join(sys.argv[1:]).strip()
    if not question:
        question = input("Consumer question: ").strip()
    main(question)
