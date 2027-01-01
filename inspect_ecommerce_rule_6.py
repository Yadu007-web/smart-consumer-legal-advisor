import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

# --------------------------------------------------
# FIND RULE 6
# --------------------------------------------------

rule = next(
    (r for r in rules if r["rule_number"] == 6),
    None
)

if rule is None:
    raise ValueError("Rule 6 not found in the source JSON.")

# --------------------------------------------------
# DISPLAY RULE
# --------------------------------------------------

print("=" * 80)
print("CONSUMER PROTECTION (E-COMMERCE) RULES, 2020")
print("RULE 6: FULL TEXT INSPECTION")
print("=" * 80)

print(f"\nRule ID: {rule['rule_id']}")
print(f"Rule Number: {rule['rule_number']}")
print(f"Rule Title: {rule['rule_title']}")
print(f"Source Version: {rule['source_version']}")
print(f"Source Pages: {rule['source_pages']}")

text = rule["full_text"]

print("\n" + "=" * 80)
print("COMPLETE RULE 6 TEXT")
print("=" * 80)

print(text)

print("\n" + "=" * 80)
print("BASIC TEXT STATISTICS")
print("=" * 80)

print(f"Characters: {len(text)}")
print(f"Words: {len(text.split())}")

print("\nRULE 6 INSPECTION COMPLETE")