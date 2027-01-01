import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

rule_8 = next(
    (rule for rule in rules if rule["rule_number"] == 8),
    None
)

if rule_8 is None:
    raise ValueError("Rule 8 not found.")

text = rule_8["full_text"]

print("=" * 75)
print("E-COMMERCE RULE 8 — ORIGINAL TEXT INSPECTION")
print("=" * 75)

print(f"\nRule ID: {rule_8['rule_id']}")
print(f"Title: {rule_8['rule_title']}")
print(f"Source version: {rule_8['source_version']}")
print(f"Source pages: {rule_8['source_pages']}")
print(f"Characters: {len(text)}")
print(f"Words: {len(text.split())}")

print("\n" + "-" * 75)
print("FULL ORIGINAL RULE 8 TEXT")
print("-" * 75)

print(text)

print("\n" + "=" * 75)
print("END OF RULE 8 INSPECTION")
print("=" * 75)