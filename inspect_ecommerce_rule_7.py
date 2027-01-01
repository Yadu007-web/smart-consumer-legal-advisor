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

rule_7 = next(
    (rule for rule in rules if rule["rule_number"] == 7),
    None
)

if rule_7 is None:
    raise ValueError("Rule 7 not found in the source JSON.")

text = rule_7["full_text"]

print("=" * 75)
print("E-COMMERCE RULE 7 — ORIGINAL TEXT INSPECTION")
print("=" * 75)

print(f"\nRule ID: {rule_7['rule_id']}")
print(f"Title: {rule_7['rule_title']}")
print(f"Source version: {rule_7['source_version']}")
print(f"Source pages: {rule_7['source_pages']}")
print(f"Characters: {len(text)}")
print(f"Words: {len(text.split())}")

print("\n" + "-" * 75)
print("FULL ORIGINAL RULE 7 TEXT")
print("-" * 75)

print(text)

print("\n" + "=" * 75)
print("END OF RULE 7 INSPECTION")
print("=" * 75)
