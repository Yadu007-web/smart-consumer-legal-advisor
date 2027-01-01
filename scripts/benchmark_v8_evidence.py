"""
GOLDEN BENCHMARK FOR THE V8 RETRIEVAL / EVIDENCE PIPELINE
=========================================================

Compares retrieval strategies on a fixed set of consumer complaints so
prompt, model, retrieval and query-expansion changes can be measured instead
of guessed.

Offline mode (default) needs no Groq API key and measures evidence coverage.
Use --live to additionally call Groq and measure answer quality / citations.

Examples:
    python scripts/benchmark_v8_evidence.py
    python scripts/benchmark_v8_evidence.py --live --case DEF-01
"""

import argparse
import contextlib
import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
GOLDEN_PATH = (
    ROOT / "data" / "knowledge_base" / "evaluation"
    / "golden_complaints_v1.json"
)
DEFAULT_OUTPUT_DIR = (
    ROOT / "data" / "knowledge_base" / "evaluation"
    / "retrieval_to_generation_interactive"
)

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import test_retrieval_to_generation_interactive_corrected_v8_final as v8
from backend.app.services.query_expansion import build_retrieval_queries
from backend.app.services.llm_retry import call_with_retry
from backend.app.services.answer_guardrails import check_answer

NO_PRIMARY_SOURCE_MARKER = "No primary legal source selected"
SUPPLEMENTARY_REMEDY_IDS = ["CPA_2019_S039_C01", "CPA_2019_S039_C02"]
REMEDY_INTENTS = {"product_defect_issue", "service_issue", "warranty_issue"}


def add_supplementary_remedies(question, evidence, coverage, kb_lookup):
    """Mirror ai_service.py's deterministic Section 39 remedy coverage."""
    intents = coverage.get("detected_intents", {})
    active = {k for k, v in intents.items() if v}
    if not REMEDY_INTENTS.intersection(active):
        return evidence

    existing = {item.get("chunk_id") for item in evidence}
    for evidence_id in SUPPLEMENTARY_REMEDY_IDS:
        if evidence_id in existing:
            continue
        record = kb_lookup.get(evidence_id)
        if record is None:
            continue
        evidence.append(v8.make_evidence_record(
            record,
            len(evidence) + 1,
            ["REMEDIES"],
            "INTEGRATION_LAYER_STATUTORY_REMEDY_COVERAGE"
        ))
        existing.add(evidence_id)
    return evidence


class _Bm25OnlyEmbeddingModel:
    """No-op embedder used by --bm25-only mode (no model downloads)."""

    def encode(self, texts, **_kwargs):
        return np.zeros((len(texts), 384), dtype="float32")


class _Bm25OnlyFaissIndex:
    """Returns no dense neighbours so only BM25 contributes."""

    def search(self, _vector, k):
        return (
            np.zeros((1, k), dtype="float32"),
            np.full((1, k), -1, dtype="int64"),
        )


class _Bm25OnlyCrossEncoder:
    """Neutral reranker: falls back to hybrid RRF ordering."""

    def predict(self, pairs, **_kwargs):
        return np.zeros(len(pairs), dtype="float32")


def matches_anchor(chunk_id, anchor):
    return str(chunk_id) == anchor or str(chunk_id).startswith(anchor + "_C")


def score_case(case, strategy, components, live=False):
    records, kb_lookup, eligible_records, index, mapping, bm25, corpus_ids, (
        embedding_model, cross_encoder
    ) = components

    question = case["complaint"]
    targets = v8.expected_provision_targets(question)
    queries = (
        [question]
        if strategy == "baseline"
        else build_retrieval_queries(question, targets)
    )
    v8.configure_base(queries)

    started = time.time()
    buffer = io.StringIO()
    error = None
    result = {
        "case_id": case["id"],
        "category": case["category"],
        "strategy": strategy,
        "queries": queries,
    }

    fused, full_reranked = [], []
    evidence, coverage = [], {}
    with contextlib.redirect_stdout(buffer):
        try:
            fused, _retrieval_details, retrieval_seconds = v8.run_retrieval(
                queries, embedding_model, index, mapping, bm25, corpus_ids
            )
            (
                _top, full_reranked, _excluded, reranking_seconds
            ) = v8.run_reranking(
                queries, fused, kb_lookup, cross_encoder
            )
            evidence, _skipped, coverage = v8.select_evidence(
                full_reranked, question, kb_lookup
            )
            evidence = add_supplementary_remedies(
                question, evidence, coverage, kb_lookup
            )
        except Exception as exc:  # noqa: BLE001 - report failures per case
            error = f"{type(exc).__name__}: {exc}"

    no_primary = bool(error) and NO_PRIMARY_SOURCE_MARKER in error
    if error and not no_primary:
        result["error"] = error
        return result

    if no_primary:
        # The live API answers these with a "need more facts" response.
        # Score them as misses so the benchmark does not hide them.
        result["status"] = "no_primary_source"
        coverage = {
            "expected": [t[0] for t in targets],
            "covered": [],
            "missing": [t[0] for t in targets],
        }
    else:
        result["status"] = "ok"

    evidence_ids = [str(item.get("chunk_id", "")) for item in evidence]
    expected_concepts = case.get("expected_concepts", [])
    expected_anchors = case.get("expected_anchors", [])

    covered_concepts = set(coverage.get("covered", []))
    concept_hits = sum(
        1 for concept in expected_concepts
        if concept in covered_concepts
    )
    anchor_hits = sum(
        1 for anchor in expected_anchors
        if any(matches_anchor(cid, anchor) for cid in evidence_ids)
    )
    first_expected_rank = None
    for rank, cid in enumerate(evidence_ids, start=1):
        if any(matches_anchor(cid, anchor) for anchor in expected_anchors):
            first_expected_rank = rank
            break

    pool_ids = [str(item.get("chunk_id", "")) for item in full_reranked]
    pool_anchor_hits = sum(
        1 for anchor in expected_anchors
        if any(matches_anchor(cid, anchor) for cid in pool_ids)
    )

    result.update({
        "fused_candidates": len(fused),
        "reranked_pool_anchor_hits": pool_anchor_hits,
        "reranked_pool_anchor_coverage": (
            round(pool_anchor_hits / len(expected_anchors), 3)
            if expected_anchors else None
        ),
        "selected_evidence_count": len(evidence_ids),
        "primary_legal_count": sum(
            1 for item in evidence if item.get("is_primary_legal_source")
        ),
        "generalqa_count": sum(
            1 for item in evidence if item.get("is_generalqa")
        ),
        "expected_concepts": expected_concepts,
        "concept_hits": concept_hits,
        "concept_coverage": (
            round(concept_hits / len(expected_concepts), 3)
            if expected_concepts else None
        ),
        "expected_anchors": expected_anchors,
        "anchor_hits": anchor_hits,
        "anchor_coverage": (
            round(anchor_hits / len(expected_anchors), 3)
            if expected_anchors else None
        ),
        "first_expected_rank": first_expected_rank,
        "v8_expected": coverage.get("expected", []),
        "v8_covered": coverage.get("covered", []),
        "v8_missing": coverage.get("missing", []),
        "retrieval_seconds": round(retrieval_seconds, 2),
        "reranking_seconds": round(reranking_seconds, 2),
        "evidence_seconds": round(time.time() - started, 2),
    })

    if live and not no_primary:
        with contextlib.redirect_stdout(buffer):
            try:
                generated_raw, usage = call_with_retry(
                    v8.call_llm, question, evidence, coverage
                )
                generated = v8.normalize_generation(generated_raw)
                generated, _mrp_audit = v8.apply_mrp_answer_requirements(
                    generated, question, evidence
                )
                audit = v8.audit_citations(generated, evidence)
            except Exception as exc:  # noqa: BLE001
                result["generation_error"] = f"{type(exc).__name__}: {exc}"
                return result

        warnings = check_answer(generated, question, evidence)
        claims = generated.get("legal_claims", [])
        result["generation"] = {
            "claims_count": len(claims),
            "claims_without_evidence_ids": sum(
                1 for c in claims if not c.get("evidence_ids")
            ),
            "invalid_citation_ids": audit.get("invalid_evidence_ids", []),
            "claims_without_citations": audit.get(
                "claims_without_citations", []
            ),
            "citation_id_structural_pass": audit.get(
                "citation_id_structural_pass"
            ),
            "elapsed_seconds": usage.get("elapsed_seconds"),
            "total_tokens": usage.get("total_tokens"),
            "model": usage.get("model"),
            "guardrail_warnings": [w["code"] for w in warnings],
            "guardrail_details": warnings,
            "answer": generated,
        }

    return result


def _count_guardrail_codes(rows):
    counts = {}
    for r in rows:
        for code in r.get("generation", {}).get("guardrail_warnings", []):
            counts[code] = counts.get(code, 0) + 1
    return counts


def summarize(rows, strategy):
    rows = [r for r in rows if r["strategy"] == strategy and "error" not in r]
    if not rows:
        return {"strategy": strategy, "cases": 0}
    no_primary_count = sum(1 for r in rows if r.get("status") == "no_primary_source")

    concept_scores = [
        r["concept_coverage"] for r in rows
        if r["concept_coverage"] is not None
    ]
    anchor_scores = [
        r["anchor_coverage"] for r in rows
        if r["anchor_coverage"] is not None
    ]
    v8_expected = sum(len(r["v8_expected"]) for r in rows)
    v8_covered = sum(
        len(set(r["v8_covered"]) & set(r["v8_expected"])) for r in rows
    )
    pool_scores = [
        r["reranked_pool_anchor_coverage"] for r in rows
        if r["reranked_pool_anchor_coverage"] is not None
    ]
    ranks = [
        r["first_expected_rank"] for r in rows
        if r["first_expected_rank"] is not None
    ]
    return {
        "strategy": strategy,
        "cases": len(rows),
        "no_primary_source_cases": no_primary_count,
        "live_generation_ok": sum(1 for r in rows if "generation" in r),
        "live_generation_errors": sum(
            1 for r in rows if "generation_error" in r
        ),
        "guardrail_warning_counts": _count_guardrail_codes(rows),
        "concept_coverage_mean": (
            round(sum(concept_scores) / len(concept_scores), 3)
            if concept_scores else None
        ),
        "anchor_coverage_mean": (
            round(sum(anchor_scores) / len(anchor_scores), 3)
            if anchor_scores else None
        ),
        "v8_target_coverage": (
            round(v8_covered / v8_expected, 3) if v8_expected else None
        ),
        "anchor_hits_total": sum(r["anchor_hits"] for r in rows),
        "expected_anchors_total": sum(
            len(r["expected_anchors"]) for r in rows
        ),
        "reranked_pool_anchor_hits_total": sum(
            r["reranked_pool_anchor_hits"] for r in rows
        ),
        "reranked_pool_anchor_coverage_mean": (
            round(sum(pool_scores) / len(pool_scores), 3)
            if pool_scores else None
        ),
        "mean_first_expected_rank": (
            round(sum(ranks) / len(ranks), 2) if ranks else None
        ),
        "generalqa_total": sum(r["generalqa_count"] for r in rows),
        "mean_evidence_seconds": round(
            sum(r["evidence_seconds"] for r in rows) / len(rows), 2
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark V8 evidence coverage across strategies."
    )
    parser.add_argument(
        "--live", action="store_true",
        help="Also call Groq for each case (requires GROQ_API_KEY)."
    )
    parser.add_argument(
        "--bm25-only", action="store_true",
        help="Skip embedding/reranker downloads; compare BM25 + RRF only."
    )
    parser.add_argument(
        "--case", help="Run only this golden case id (e.g. DEF-01)."
    )
    parser.add_argument(
        "--output", help="Path for the JSON report."
    )
    parser.add_argument(
        "--golden", default=str(GOLDEN_PATH),
        help="Golden JSON file (default: golden_complaints_v1.json).",
    )
    args = parser.parse_args()

    golden_path = Path(args.golden)
    with open(golden_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    if args.case:
        cases = [c for c in cases if c["id"] == args.case]
        if not cases:
            raise SystemExit(f"Unknown case id: {args.case}")

    print("Loading knowledge base, retrieval components and models once...")
    with contextlib.redirect_stdout(io.StringIO()):
        records, kb_lookup, eligible_records = v8.load_knowledge_base()
        index, mapping, bm25, corpus_ids = v8.load_retrieval_components(
            eligible_records
        )
        if args.bm25_only:
            embedding_model = _Bm25OnlyEmbeddingModel()
            cross_encoder = _Bm25OnlyCrossEncoder()
            index = _Bm25OnlyFaissIndex()
        else:
            embedding_model, cross_encoder = v8.load_models()
    components = (
        records, kb_lookup, eligible_records, index, mapping, bm25,
        corpus_ids, (embedding_model, cross_encoder)
    )

    rows = []
    for case in cases:
        for strategy in ("baseline", "expanded"):
            row = score_case(
                case, strategy, components, live=args.live
            )
            rows.append(row)
            status = row.get("error") or row.get("generation_error")
            if row.get("status") == "no_primary_source":
                status = "NO_PRIMARY_SOURCE (scored as misses)"
            print(
                f"{case['id']:7s} {strategy:8s} "
                f"anchors={row.get('anchor_hits', '-')}/"
                f"{len(case['expected_anchors'])} "
                f"concepts={row.get('concept_hits', '-')}/"
                f"{len(case['expected_concepts'])} "
                f"first_rank={row.get('first_expected_rank', '-')} "
                f"time={row.get('evidence_seconds', '-')}s"
                + (f" ERROR={status}" if status else "")
            )
            for detail in row.get("generation", {}).get("guardrail_details", []):
                print(f"          ! {detail['code']}: {detail['excerpt'][:220]}")

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "golden_set": str(golden_path.resolve().relative_to(ROOT)),
        "model": v8.LLM_MODEL,
        "live": args.live,
        "bm25_only": args.bm25_only,
        "strategies": {
            "baseline": "original complaint only",
            "expanded": "complaint + up to 3 legal-concept queries",
        },
        "summary": {
            "baseline": summarize(rows, "baseline"),
            "expanded": summarize(rows, "expanded"),
        },
        "cases": rows,
    }

    output = Path(args.output) if args.output else (
        DEFAULT_OUTPUT_DIR / (
            "benchmark_v8_evidence_"
            + datetime.now().strftime("%Y%m%d_%H%M%S") + ".json"
        )
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\nSUMMARY")
    for strategy, summary in report["summary"].items():
        print(f"  {strategy:8s} {json.dumps(summary)}")
    print("\nReport saved:", output)


if __name__ == "__main__":
    main()
