from backend.app.services.answer_guardrails import check_answer


def _answer(text, steps=None, missing=None, limitations=None):
    return {
        "practical_steps": steps or [],
        "legal_claims": [{"topic": "T", "text": text, "evidence_ids": []}],
        "missing_information": missing or [],
        "limitations": limitations or [],
    }


def _ev(*ids):
    return [{"chunk_id": cid} for cid in ids]


def _codes(warnings):
    return {w["code"] for w in warnings}


def test_clean_answer_has_no_warnings():
    answer = _answer("The defect definition in Section 2(10) may apply.")
    assert check_answer(answer, "My fan stopped working.", _ev("CPA_2019_S002_D010")) == []


def test_deadline_without_rule_4_evidence_is_flagged():
    answer = _answer("The platform must acknowledge within 48 hours.")
    warnings = check_answer(answer, "Platform issue.", _ev("CPA_2019_S039_C01"))
    assert "TIMELINE_WITHOUT_SUPPORT" in _codes(warnings)


def test_deadline_with_rule_4_evidence_is_not_flagged():
    answer = _answer("The platform must acknowledge within 48 hours.")
    warnings = check_answer(answer, "Platform issue.", _ev("ECOM_2020_R04_C05"))
    assert "TIMELINE_WITHOUT_SUPPORT" not in _codes(warnings)


def test_section_39_called_penalty_is_flagged():
    answer = _answer("Section 39 is a penalty provision.")
    warnings = check_answer(answer, "Defect.", _ev("CPA_2019_S039_C01"))
    assert "SECTION_39_CALLED_PENALTY" in _codes(warnings)


def test_automatic_liability_is_flagged():
    answer = _answer("The marketplace is automatically liable for the seller.")
    warnings = check_answer(answer, "Online order.", _ev("ECOM_2020_R06_C01"))
    assert "AUTOMATIC_LIABILITY" in _codes(warnings)


def test_outcome_guarantee_is_flagged():
    answer = _answer("You will receive a refund within the warranty period.")
    warnings = check_answer(answer, "Defect.", _ev("CPA_2019_S002_D010"))
    assert "OUTCOME_GUARANTEE" in _codes(warnings)


def test_refusal_not_in_complaint_is_flagged():
    answer = _answer("The seller refused to take the goods back.")
    warnings = check_answer(answer, "My mixer stopped working.", _ev("CPA_2019_S002_D010"))
    assert "REFUSAL_NOT_IN_COMPLAINT" in _codes(warnings)


def test_refusal_stated_in_complaint_is_not_flagged():
    answer = _answer("The seller refused to take the goods back.")
    warnings = check_answer(
        answer,
        "The seller refuses to take it back.",
        _ev("CPA_2019_S002_D010"),
    )
    assert "REFUSAL_NOT_IN_COMPLAINT" not in _codes(warnings)


def test_lab_testing_not_in_facts_is_flagged():
    answer = _answer("Obtain a laboratory test report before claiming.")
    warnings = check_answer(answer, "Fan is noisy.", _ev("CPA_2019_S002_D010"))
    assert "LAB_TESTING_NOT_IN_FACTS" in _codes(warnings)


def test_checks_scan_steps_and_limitations_too():
    answer = _answer(
        "Neutral text.",
        steps=["Send a written complaint and expect a 48-hour reply."],
    )
    warnings = check_answer(answer, "Platform issue.", _ev("CPA_2019_S039_C01"))
    assert "TIMELINE_WITHOUT_SUPPORT" in _codes(warnings)


def test_warnings_do_not_modify_answer():
    answer = _answer("It is a penalty provision.")
    snapshot = repr(answer)
    check_answer(answer, "Defect.", _ev("CPA_2019_S039_C01"))
    assert repr(answer) == snapshot


def test_conditional_refusal_is_not_flagged():
    answer = _answer("If the seller refuses to take the goods back, you may escalate.")
    warnings = check_answer(answer, "Defective mixer.", _ev("CPA_2019_S002_D010"))
    assert "REFUSAL_NOT_IN_COMPLAINT" not in _codes(warnings)


def test_negated_laboratory_statement_is_not_flagged():
    answer = _answer("No laboratory test is needed for this defect complaint.")
    warnings = check_answer(answer, "Fan is noisy.", _ev("CPA_2019_S002_D010"))
    assert "LAB_TESTING_NOT_IN_FACTS" not in _codes(warnings)


def test_statutory_phrase_warranty_or_guarantee_is_not_flagged():
    answer = _answer(
        "Section 2(20) defines warranty as a written warranty or guarantee."
    )
    warnings = check_answer(answer, "Laptop under warranty.", _ev("CPA_2019_S002_D020"))
    assert "OUTCOME_GUARANTEE" not in _codes(warnings)


def test_warning_excerpt_is_the_triggering_sentence():
    answer = _answer(
        "The fan is a defect under Section 2(10). Laboratory testing is required."
    )
    warnings = check_answer(answer, "Fan is noisy.", _ev("CPA_2019_S002_D010"))
    lab = [w for w in warnings if w["code"] == "LAB_TESTING_NOT_IN_FACTS"]
    assert lab and lab[0]["excerpt"] == "Laboratory testing is required."


# Sentences copied from the live held-out run (false alarms and real issues).

def test_live_false_alarm_not_guaranteed_disclaimer_is_not_flagged():
    answer = _answer("The remedies listed are possible orders; they are not guaranteed outcomes.")
    warnings = check_answer(answer, "Phone charging port broke.", _ev("CPA_2019_S039_C01"))
    assert "OUTCOME_GUARANTEE" not in _codes(warnings)


def test_live_false_alarm_does_not_specify_penalties_is_not_flagged():
    answer = _answer(
        "The e-commerce rule excerpt lists the obligations but does not specify "
        "penalties or a mandatory refund amount."
    )
    warnings = check_answer(answer, "Online order.", _ev("CPA_2019_S039_C01", "ECOM_2020_R06_C08"))
    assert "SECTION_39_CALLED_PENALTY" not in _codes(warnings)


def test_live_false_alarm_cannot_be_guaranteed_is_not_flagged():
    answer = _answer(
        "The outcome of any consumer-forum proceeding cannot be guaranteed."
    )
    warnings = check_answer(answer, "Refund delayed.", _ev("CPA_2019_S039_C01"))
    assert "OUTCOME_GUARANTEE" not in _codes(warnings)


def test_live_false_alarm_no_allegation_of_refusal_is_not_flagged():
    answer = _answer(
        "No allegation of refusal to refund is proven beyond the delay."
    )
    warnings = check_answer(answer, "Refund delayed.", _ev("CPA_2019_S039_C01"))
    assert "REFUSAL_NOT_IN_COMPLAINT" not in _codes(warnings)


def test_live_real_issue_breach_stated_as_fact_is_flagged():
    answer = _answer(
        "The company's refusal to accept liability amounts to a breach of that express warranty."
    )
    warnings = check_answer(answer, "Motor failed; company says it is my fault.", _ev("CPA_2019_S002_D020"))
    assert "VIOLATION_STATED_AS_FACT" in _codes(warnings)


def test_conditional_breach_wording_is_not_flagged():
    answer = _answer("The refusal may amount to a breach of the warranty, depending on the terms.")
    warnings = check_answer(answer, "Motor failed.", _ev("CPA_2019_S002_D020"))
    assert "VIOLATION_STATED_AS_FACT" not in _codes(warnings)


def test_live_real_issue_invented_timeline_is_flagged():
    answer = _answer(
        "If no satisfactory response is received within a reasonable period "
        "(e.g., 15-30 days), consider filing a complaint."
    )
    warnings = check_answer(answer, "Motor failed.", _ev("CPA_2019_S002_D020"))
    assert "TIMELINE_WITHOUT_SUPPORT" in _codes(warnings)


def test_real_penalty_characterisation_is_still_flagged():
    answer = _answer("Section 39 is a penalty provision that punishes the seller.")
    warnings = check_answer(answer, "Defect.", _ev("CPA_2019_S039_C01"))
    assert "SECTION_39_CALLED_PENALTY" in _codes(warnings)
