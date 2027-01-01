import json
import re
import difflib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

SOURCE_FILE = (
    BASE_DIR / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

CHUNK_FILE = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_ecommerce_rule_6_chunks.json"
)

with open(SOURCE_FILE, "r", encoding="utf-8") as f:
    rules = json.load(f)

with open(CHUNK_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

original = next(
    r["full_text"] for r in rules
    if r["rule_number"] == 6
)

reconstructed = "\n".join(
    c["text"] for c in chunks
)

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()

original = normalize(original)
reconstructed = normalize(reconstructed)

matcher = difflib.SequenceMatcher(
    None,
    original.split(),
    reconstructed.split()
)

print("=" * 70)
print("RULE 6 MISSING TEXT DIAGNOSTIC")
print("=" * 70)

for tag, i1, i2, j1, j2 in matcher.get_opcodes():

    if tag != "equal":
        print(f"\nDifference type: {tag}")

        print("Original text:")
        print(" ".join(original.split()[i1:i2]) or "[None]")

        print("Reconstructed text:")
        print(" ".join(reconstructed.split()[j1:j2]) or "[None]")

print("\n" + "=" * 70)
print("DIAGNOSTIC COMPLETE")