import sys
import threading
import time
from pathlib import Path
from typing import Any

# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = ROOT_DIR / "scripts"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


# ============================================================
# IMPORT FROZEN V8 PIPELINE
# ============================================================

import test_retrieval_to_generation_interactive_corrected_v8_final as v8

from backend.app.services.query_expansion import build_retrieval_queries
from backend.app.services.llm_retry import call_with_retry
from backend.app.services.answer_guardrails import check_answer

# Raised by the frozen V8 evidence selector when no primary statute is found.
NO_PRIMARY_SOURCE_MARKER = "No primary legal source selected"


# ============================================================
# SERVICE STATE
# ============================================================

_pipeline_lock = threading.RLock()

_pipeline_initialized = False

_kb_records = None
_kb_lookup = None
_eligible_records = None

_faiss_index = None
_faiss_mapping = None
_bm25 = None
_corpus_ids = None

_embedding_model = None
_cross_encoder = None


# ============================================================
# INITIALIZE PIPELINE
# ============================================================

def initialize_pipeline():
    """
    Load the knowledge base, retrieval components and models once.

    Subsequent requests reuse the loaded components.
    """

    global _pipeline_initialized

    global _kb_records
    global _kb_lookup
    global _eligible_records

    global _faiss_index
    global _faiss_mapping
    global _bm25
    global _corpus_ids

    global _embedding_model
    global _cross_encoder

    with _pipeline_lock:

        if _pipeline_initialized:
            return

        print("\nInitializing Smart Consumer Legal Advisor AI pipeline...")

        # Load legal knowledge base.
        (
            _kb_records,
            _kb_lookup,
            _eligible_records
        ) = v8.load_knowledge_base()

        # Load FAISS, BM25 and mappings.
        (
            _faiss_index,
            _faiss_mapping,
            _bm25,
            _corpus_ids
        ) = v8.load_retrieval_components(
            _eligible_records
        )

        # Load embedding and reranking models.
        (
            _embedding_model,
            _cross_encoder
        ) = v8.load_models()

        _pipeline_initialized = True

        print("AI pipeline initialized successfully.")

        print("Knowledge base records:", len(_kb_records))
        print("Eligible records:", len(_eligible_records))


# ============================================================
# MRP HARD-CODED EXAMPLE PROTECTION
# ============================================================

def sanitize_mrp_claims(generated: dict, evidence: list):
    """
    Prevent V8's hardcoded example amounts from being presented
    as facts in unrelated consumer complaints.

    The underlying Rule 18(2) evidence ID is preserved.
    """

    rule_id = v8.LEGAL_METROLOGY_RULE_18_2_ID

    evidence_ids = {
        item.get("chunk_id")
        for item in evidence
    }

    if rule_id not in evidence_ids:
        return generated

    for claim in generated.get("legal_claims", []):

        if rule_id not in claim.get("evidence_ids", []):
            continue

        claim["text"] = (
            "Rule 18(2) of the Legal Metrology (Packaged "
            "Commodities) Rules, 2011 prohibits selling a covered "
            "packaged commodity above its applicable retail sale "
            "price. Whether this complaint establishes a violation "
            "depends on confirming that the item is a covered "
            "pre-packaged commodity, identifying the applicable "
            "retail sale price, and checking whether a legally "
            "valid revised price or exception applies."
        )

    # Remove hardcoded example amounts from missing-information text.
    generated["missing_information"] = [
        item.replace("₹2,000", "the applicable retail sale price")
        for item in generated.get("missing_information", [])
    ]

    return generated


# ============================================================
# MAIN AI RESPONSE FUNCTION
# ============================================================

def _insufficient_source_response(
    *,
    question: str,
    queries: list[str],
    fused_count: int,
    reranked_count: int,
    retrieval_details: Any,
    retrieval_time: float,
    reranking_time: float,
    total_seconds: float,
) -> dict[str, Any]:
    """Structured answer for complaints with no matching primary statute."""

    return {
        "answer": {
            "practical_steps": [
                "Keep the bill or invoice, order confirmation, warranty "
                "card, photos, and all written communication with the seller "
                "or service provider.",
                "Describe the product or service, the problem, and the "
                "seller's response in more detail, then ask again so the "
                "system can look for applicable provisions.",
            ],
            "legal_claims": [],
            "missing_information": [
                "The complaint does not yet describe a specific defect, "
                "deficiency, unfair trade practice, or other issue that "
                "matches a provision in the knowledge base.",
            ],
            "limitations": [
                "No primary legal provision in the knowledge base matched "
                "this complaint, so no legal conclusion is given.",
                "AI-generated legal guidance is preliminary information, not "
                "a substitute for advice from a qualified advocate.",
            ],
        },
        "evidence": [],
        "citation_audit": {},
        "guardrail_warnings": [],
        "evidence_coverage": {"covered": [], "missing": [], "no_primary_source": True},
        "mrp_quality_audit": {"applied": False, "reason": "No primary source matched"},
        "retrieval_metadata": {
            "retrieval_queries": queries,
            "retrieval_details": v8.json_safe(retrieval_details),
            "fused_candidate_count": fused_count,
            "reranked_candidate_count": reranked_count,
            "selected_evidence_count": 0,
        },
        "generation_metadata": {},
        "performance": {
            "retrieval_seconds": round(retrieval_time, 2),
            "reranking_seconds": round(reranking_time, 2),
            "total_seconds": round(total_seconds, 2),
        },
        "limitations": [
            "No primary legal source matched; the answer is a request for more facts.",
        ],
        "pipeline_version": "V8_FINAL",
        "model": v8.LLM_MODEL,
        "semantic_support_verified": False,
    }


def generate_legal_response(question: str) -> dict[str, Any]:
    """
    Execute the frozen V8 retrieval-to-generation pipeline.

    Returns a structured response suitable for persistence
    in the consultation messaging system.
    """

    if not isinstance(question, str) or not question.strip():
        raise ValueError("A non-empty consumer complaint is required.")

    question = question.strip()

    if len(question) > 10000:
        raise ValueError(
            "Consumer complaint exceeds the maximum allowed length."
        )

    with _pipeline_lock:

        initialize_pipeline()

        total_start = time.time()

        # Use the original complaint plus derived legal-concept queries so
        # live API retrieval matches the V8 evaluation workflow.
        queries = build_retrieval_queries(
            question,
            targets=v8.expected_provision_targets(question),
        )

        # V8 changes shared V2 configuration.
        v8.configure_base(queries)

        # ----------------------------------------------------
        # STEP 1: HYBRID RETRIEVAL
        # ----------------------------------------------------

        (
            fused,
            retrieval_details,
            retrieval_time
        ) = v8.run_retrieval(
            queries,
            _embedding_model,
            _faiss_index,
            _faiss_mapping,
            _bm25,
            _corpus_ids
        )

        # ----------------------------------------------------
        # STEP 2: CROSS-ENCODER RERANKING
        # ----------------------------------------------------

        (
            top_reranked,
            full_reranked,
            excluded,
            reranking_time
        ) = v8.run_reranking(
            queries,
            fused,
            _kb_lookup,
            _cross_encoder
        )

        # ----------------------------------------------------
        # STEP 3: EVIDENCE SELECTION
        # ----------------------------------------------------

        try:
            (
                evidence,
                applicability_skipped,
                evidence_coverage
            ) = v8.select_evidence(
                full_reranked,
                question,
                _kb_lookup
            )
        except RuntimeError as exc:
            if NO_PRIMARY_SOURCE_MARKER not in str(exc):
                raise

            # No statute matched this complaint. Answer safely instead of
            # failing the request; no legal claims are generated.
            return _insufficient_source_response(
                question=question,
                queries=queries,
                fused_count=len(fused),
                reranked_count=len(full_reranked),
                retrieval_details=retrieval_details,
                retrieval_time=retrieval_time,
                reranking_time=reranking_time,
                total_seconds=time.time() - total_start,
            )
        # ----------------------------------------------------
        # SUPPLEMENTARY SECTION 39 REMEDY EVIDENCE
        # ----------------------------------------------------

        detected_intents = evidence_coverage.get(
            "detected_intents", []
        )

        remedy_relevant_intents = {
            "product_defect_issue",
            "service_issue",
            "warranty_issue"
        }

        if remedy_relevant_intents.intersection(detected_intents):

            required_remedy_ids = [
                "CPA_2019_S039_C01",
                "CPA_2019_S039_C02"
            ]

            existing_ids = {
                item.get("chunk_id")
                for item in evidence
            }

            for evidence_id in required_remedy_ids:

                if evidence_id in existing_ids:
                    continue

                record = _kb_lookup.get(evidence_id)

                if record is None:
                    continue

                supplementary = v8.make_evidence_record(
                    record,
                    len(evidence) + 1,
                    ["REMEDIES"],
                    "INTEGRATION_LAYER_STATUTORY_REMEDY_COVERAGE"
                )

                evidence.append(supplementary)
                existing_ids.add(evidence_id)

            evidence_coverage["supplementary_remedy_ids"] = [
                evidence_id
                for evidence_id in required_remedy_ids
                if evidence_id in existing_ids
            ]
        if not evidence:
            raise RuntimeError(
                "The retrieval pipeline could not identify "
                "suitable legal evidence."
            )

        # ----------------------------------------------------
        # STEP 4: LLM GENERATION
        # ----------------------------------------------------

        (
            generated_raw,
            generation_usage
        ) = call_with_retry(
            v8.call_llm,
            question,
            evidence,
            evidence_coverage
        )

        generated = v8.normalize_generation(generated_raw)

        # ----------------------------------------------------
        # STEP 5: DETERMINISTIC MRP REQUIREMENTS
        # ----------------------------------------------------

        (
            generated,
            mrp_quality_audit
        ) = v8.apply_mrp_answer_requirements(
            generated,
            question,
            evidence
        )

        # Protect against hardcoded example amounts.
        generated = sanitize_mrp_claims(
            generated,
            evidence
        )

        # ----------------------------------------------------
        # STEP 6: CITATION AUDIT
        # ----------------------------------------------------

        citation_audit = v8.audit_citations(
            generated,
            evidence
        )

        # Advisory checks for overreach the prompt forbids. Never alters
        # the answer; warnings are stored with the response for review.
        guardrail_warnings = check_answer(generated, question, evidence)

        # ----------------------------------------------------
        # STEP 7: RESPONSE METADATA
        # ----------------------------------------------------

        total_time = time.time() - total_start

        safe_evidence = v8.json_safe(evidence)

        safe_generated = v8.json_safe(generated)

        safe_coverage = v8.json_safe(evidence_coverage)

        safe_audit = v8.json_safe(citation_audit)

        safe_mrp_audit = v8.json_safe(mrp_quality_audit)

        safe_retrieval_details = v8.json_safe(retrieval_details)

        safe_top_reranked = v8.json_safe(top_reranked)

        # ----------------------------------------------------
        # FINAL RESPONSE
        # ----------------------------------------------------

        return {
            "answer": safe_generated,

            "evidence": safe_evidence,

            "citation_audit": safe_audit,

            "guardrail_warnings": guardrail_warnings,

            "evidence_coverage": safe_coverage,

            "mrp_quality_audit": safe_mrp_audit,

            "retrieval_metadata": {
                "retrieval_queries": queries,

                "retrieval_details": safe_retrieval_details,

                "top_reranked_candidates": safe_top_reranked,

                "fused_candidate_count": len(fused),

                "reranked_candidate_count": len(full_reranked),

                "excluded_candidate_count": len(excluded),

                "applicability_skipped_candidates": (
                    v8.json_safe(applicability_skipped)
                ),

                "selected_evidence_count": len(evidence)
            },

            "generation_metadata": v8.json_safe(generation_usage),

            "performance": {
                "retrieval_seconds": round(retrieval_time, 2),

                "reranking_seconds": round(reranking_time, 2),

                "total_seconds": round(total_time, 2)
            },

            "limitations": [
                "AI-generated legal guidance is preliminary information, not a substitute for advice from a qualified advocate.",

                "Citation ID validation does not establish semantic correctness.",

                "Every generated legal claim requires source-to-claim verification.",

                "The knowledge base may not contain every applicable law or legal development.",

                "Legal applicability depends on the facts and supporting documents.",

                "The system does not make binding legal determinations.",

                "The MRP conclusion is conditional on the product being covered by the applicable Legal Metrology Rules."
            ],

            "pipeline_version": "V8_FINAL",

            "model": v8.LLM_MODEL,

            "semantic_support_verified": False
        }