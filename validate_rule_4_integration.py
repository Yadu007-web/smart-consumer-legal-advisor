import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNK_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

INPUT_FILE = CHUNK_DIR / "all_legal_chunks_section_39_integrated.json"
OUTPUT_FILE = CHUNK_DIR / "all_legal_chunks_rule_4_integrated.json"
REPLACEMENT_FILE = CHUNK_DIR / "consumer_protection_ecommerce_rule_4_chunks.json"

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

original = load_json(INPUT_FILE)
integrated = load_json(OUTPUT_FILE)
replacement = load_json(REPLACEMENT_FILE)

original_ids = {c["chunk_id"] for c in original}
replacement_ids = {c["chunk_id"] for c in replacement}
integrated_ids = {c["chunk_id"] for c in integrated}

expected_unchanged = [
    c for c in original if c["chunk_id"] != "ECOM_2020_R04"
]

actual_unchanged = [
    c for c in integrated
    if not c["chunk_id"].startswith("ECOM_2020_R04_")
]

actual_replacement = [
    c for c in integrated
    if c["chunk_id"].startswith("ECOM_2020_R04_")
]

checks = {
    "Original Rule 4 removed":
        "ECOM_2020_R04" not in integrated_ids,

    "All 8 replacement chunks present":
        len(actual_replacement) == 8
        and {c["chunk_id"] for c in actual_replacement} == replacement_ids,

    "All other chunks preserved":
        expected_unchanged == actual_unchanged,

    "Unique chunk IDs":
        len(integrated_ids) == len(integrated),

    "Total chunk count correct":
        len(integrated) == len(original) - 1 + 8,

    "No empty chunks":
        all(c.get("text", "").strip() for c in integrated),
}

print("RULE 4 INTEGRATION VALIDATION")
print("=" * 60)

for name, passed in checks.items():
    print(f"{name}: {passed}")

print("\nVALIDATION RESULT")

if all(checks.values()):
    print("RULE 4 INTEGRATION PASSED")
else:
    print("RULE 4 INTEGRATION FAILED")
    raise AssertionError("Integration validation failed.")