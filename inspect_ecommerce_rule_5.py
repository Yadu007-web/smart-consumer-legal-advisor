import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

rule = next(
    (item for item in rules if item["rule_number"] == 5),
    None
)

if rule is None:
    raise ValueError("E-Commerce Rule 5 not found.")

text = rule["full_text"]

print("=" * 75)
print("E-COMMERCE RULE 5 — STRUCTURE INSPECTION")
print("=" * 75)

print(f"Rule ID: {rule['rule_id']}")
print(f"Rule Number: {rule['rule_number']}")
print(f"Title: {rule['rule_title']}")
print(f"Characters: {len(text):,}")
print(f"Words: {len(text.split()):,}")

print("\nFULL RULE TEXT")
print("-" * 75)
print(text)

print("\n" + "=" * 75)
print("INSPECTION COMPLETE")
print("=" * 75)