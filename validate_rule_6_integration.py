import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNK_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

INPUT_FILE = CHUNK_DIR / "all_legal_chunks_rule_5_integrated.json"
OUTPUT_FILE = CHUNK_DIR / "all_legal_chunks_rule_6_integrated.json"
REPLACEMENT_FILE = CHUNK_DIR / "consumer_protection_ecommerce_rule_6_chunks.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


original = load_json(INPUT_FILE)
integrated = load_json(OUTPUT_FILE)
replacement = load_json(REPLACEMENT_FILE)

expected_unchanged = [
    c for c in original
    if c["chunk_id"] != "ECOM_2020_R06"
]

actual_unchanged = [
    c for c in integrated
    if not c["chunk_id"].startswith("ECOM_2020_R06_")
]

actual_replacement = [
    c for c in integrated
    if c["chunk_id"].startswith("ECOM_2020_R06_")
]

replacement_ids = {
    c["chunk_id"] for c in replacement
}

actual_replacement_ids = {
    c["chunk_id"] for c in actual_replacement
}

checks = {
    "Original Rule 6 removed":
        not any(
            c["chunk_id"] == "ECOM_2020_R06"
            for c in integrated
        ),

    "All 8 replacement chunks present":
        len(actual_replacement) == 8
        and actual_replacement_ids == replacement_ids,

    "All other chunks preserved":
        expected_unchanged == actual_unchanged,

    "Unique chunk IDs":
        len({c["chunk_id"] for c in integrated}) == len(integrated),

    "Total chunk count correct":
        len(integrated) == len(original) - 1 + 8,

    "No empty chunks":
        all(c.get("text", "").strip() for c in integrated)
}

print("RULE 6 INTEGRATION VALIDATION")
print("=" * 60)

for name, passed in checks.items():
    print(f"{name}: {passed}")

print("\nVALIDATION RESULT")

if all(checks.values()):
    print("RULE 6 INTEGRATION PASSED")
else:
    print("RULE 6 INTEGRATION FAILED")
    raise AssertionError("Integration validation failed.")
