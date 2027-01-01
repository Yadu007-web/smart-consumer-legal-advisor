import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_ecommerce_rule_8_chunks.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

rule = next(
    (r for r in rules if r["rule_number"] == 8),
    None
)

if rule is None:
    raise ValueError("Rule 8 not found.")

chunk = {
    "chunk_id": "ECOM_2020_R08",
    "chunk_type": "legal_rule",
    "rule_number": 8,
    "rule_title": rule["rule_title"],
    "text": rule["full_text"].strip(),
    "source_document": rule["source_document"],
    "source_version": rule["source_version"],
    "notification_date": rule["notification_date"],
    "notification_number": rule["notification_number"],
    "source_pages": rule["source_pages"],
}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        [chunk],
        file,
        indent=4,
        ensure_ascii=False
    )

print("E-COMMERCE RULE 8 CHUNKING COMPLETE")
print("=" * 60)

print(f"Rule ID: {chunk['chunk_id']}")
print(f"Words: {len(chunk['text'].split())}")
print(f"Characters: {len(chunk['text'])}")
print(f"Total chunks: 1")
print(f"Output: {OUTPUT_FILE}")