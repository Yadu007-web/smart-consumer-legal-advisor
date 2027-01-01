import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"


def _prompt():
    if str(SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(SCRIPTS_DIR))
    import test_retrieval_to_generation_interactive_corrected_v8_final as v8

    return v8.SYSTEM_PROMPT


def test_warranty_rule_is_not_specific_to_cooling_faults():
    # Rule 35 applies to any unresolved warranty repair, not only refrigerators.
    assert "cooling fault" not in _prompt()
    assert "the fault the complaint reports" in _prompt()
