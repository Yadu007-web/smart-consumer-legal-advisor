import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


@pytest.fixture(scope="module")
def v8():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import test_retrieval_to_generation_interactive_corrected_v8_final as module

    return module


def test_counterfeit_online_delivery_is_wrong_product(v8):
    q = (
        "I ordered a branded sports shoe from an e-commerce site and received "
        "a copy of a different brand. The seller says it is not responsible."
    )
    intent = v8.detect_complaint_intents(q)
    assert intent["online_transaction"]
    assert intent["wrong_product_or_model"]


def test_refusal_to_take_back_sets_refund_flags(v8):
    q = "I bought a kettle online and the seller refuses to take it back."
    intent = v8.detect_complaint_intents(q)
    assert intent["refund_requested"]
    assert intent["refund_refusal_alleged"]


def test_plain_defect_complaint_is_not_wrong_product(v8):
    q = "My ceiling fan stopped working after three months."
    intent = v8.detect_complaint_intents(q)
    assert not intent["wrong_product_or_model"]
    assert intent["product_defect_issue"]
