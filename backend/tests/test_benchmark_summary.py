import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _bench():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import benchmark_v8_evidence as bench

    return bench


def _row(**extra):
    base = {
        "strategy": "expanded",
        "anchor_hits": 1,
        "expected_anchors": ["A"],
        "reranked_pool_anchor_hits": 1,
        "reranked_pool_anchor_coverage": 1.0,
        "anchor_coverage": 1.0,
        "concept_coverage": 1.0,
        "first_expected_rank": 1,
        "v8_expected": ["X"],
        "v8_covered": ["X"],
        "generalqa_count": 0,
        "evidence_seconds": 0.1,
        "status": "ok",
    }
    base.update(extra)
    return base


def test_summary_counts_live_generation_and_guardrails():
    bench = _bench()
    rows = [
        _row(generation={"guardrail_warnings": ["TIMELINE_WITHOUT_SUPPORT"]}),
        _row(generation={"guardrail_warnings": []}),
        _row(generation_error="HTTPError: 429"),
    ]
    summary = bench.summarize(rows, "expanded")
    assert summary["live_generation_ok"] == 2
    assert summary["live_generation_errors"] == 1
    assert summary["guardrail_warning_counts"] == {"TIMELINE_WITHOUT_SUPPORT": 1}


def test_summary_live_fields_are_zero_for_offline_runs():
    bench = _bench()
    summary = bench.summarize([_row()], "expanded")
    assert summary["live_generation_ok"] == 0
    assert summary["live_generation_errors"] == 0
    assert summary["guardrail_warning_counts"] == {}
