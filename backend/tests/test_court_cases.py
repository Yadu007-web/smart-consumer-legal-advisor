import json

import pytest

from backend.app.services import court_case_service as svc


def test_real_case_file_passes_validation():
    cases = svc.load_cases()
    assert len(cases) >= 10
    assert all(c["source_url"].startswith("https://") for c in cases)
    assert len({c["case_id"] for c in cases}) == len(cases)


def test_loader_rejects_missing_required_field(tmp_path):
    bad = tmp_path / "cases.json"
    bad.write_text(json.dumps([{"case_id": "X"}]), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        svc.load_cases(bad)


def test_loader_rejects_non_https_source(tmp_path):
    record = {f: "x" for f in svc.REQUIRED_FIELDS}
    record["case_id"] = "X"
    record["source_url"] = "http://example.com/order"
    bad = tmp_path / "cases.json"
    bad.write_text(json.dumps([record]), encoding="utf-8")
    with pytest.raises(ValueError, match="https"):
        svc.load_cases(bad)


def test_loader_rejects_duplicate_ids(tmp_path):
    record = {f: "x" for f in svc.REQUIRED_FIELDS}
    record["source_url"] = "https://example.com/a"
    bad = tmp_path / "cases.json"
    bad.write_text(json.dumps([record, record]), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate"):
        svc.load_cases(bad)


def test_non_refund_question_returns_no_cases():
    assert svc.find_refund_cases("My phone is defective, what can I do?") == []
    assert svc.find_refund_cases("I want to know my consumer rights.") == []


def test_refund_question_returns_only_cases_from_the_file():
    file_ids = {c["case_id"] for c in svc.load_cases()}
    results = svc.find_refund_cases("The seller refuses to refund my money.")
    assert results
    assert {c["case_id"] for c in results} <= file_ids


def test_wrong_item_online_refund_ranks_matching_cases_first():
    results = svc.find_refund_cases(
        "I ordered shoes online and received a different brand. I want a refund."
    )
    top = results[0]
    assert "wrong_product" in top["tags"]
    assert "online" in top["tags"]


def test_limit_is_respected():
    results = svc.find_refund_cases("I want a refund for my defective phone.", limit=2)
    assert len(results) == 2


def test_defect_refund_question_ranks_defect_cases_first():
    results = svc.find_refund_cases("My fan is defective. I want my money back.")
    assert "defect" in results[0]["tags"]
