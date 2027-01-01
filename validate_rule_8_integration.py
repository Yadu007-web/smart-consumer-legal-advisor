import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNK_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

PREVIOUS_FILE = CHUNK_DIR / "all_legal_chunks_rule_7_integrated.json"
REPLACEMENT_FILE = CHUNK_DIR / "consumer_protection_ecommerce_rule_8_chunks.json"
INTEGRATED_FILE = CHUNK_DIR / "all_legal_chunks_rule_8_integrated.json"

TARGET_ID = "ECOM_2020_R08"

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

previous = load_json(PREVIOUS_FILE)
replacement = load_json(REPLACEMENT_FILE)
integrated = load_json(INTEGRATED_FILE)

previous_rule_8 = [
    c for c in previous if c["chunk_id"] == TARGET_ID
]

integrated_rule_8 = [
    c for c in integrated if c["chunk_id"] == TARGET_ID
]

previous_other = [
    c for c in previous if c["chunk_id"] != TARGET_ID
]

integrated_other = [
    c for c in integrated if c["chunk_id"] != TARGET_ID
]

checks = {
    "Original Rule 8 existed exactly once": len(previous_rule_8) == 1,
    "Exactly one replacement Rule 8 exists": len(integrated_rule_8) == 1,
    "Replacement matches source chunk": integrated_rule_8 == replacement,
    "All other chunks preserved": previous_other == integrated_other,
    "Unique chunk IDs": len({
        c["chunk_id"] for c in integrated
    }) == len(integrated),
    "Total chunk count correct": len(integrated) == len(previous),
    "No empty chunks": all(
        c.get("text", "").strip() for c in integrated
    ),
    "Rule 8 reference correct": integrated_rule_8[0]["rule_number"] == 8,
}

print("RULE 8 INTEGRATION VALIDATION")
print("=" * 60)

print(f"Previous chunks: {len(previous)}")
print(f"Integrated chunks: {len(integrated)}")
print(f"Rule 8 replacement chunks: {len(integrated_rule_8)}")

for name, result in checks.items():
    print(f"{name}: {result}")

print("\nVALIDATION RESULT")

if all(checks.values()):
    print("RULE 8 INTEGRATION PASSED")
else:
    print("RULE 8 INTEGRATION FAILED")
    raise AssertionError("Rule 8 integration validation failed.")