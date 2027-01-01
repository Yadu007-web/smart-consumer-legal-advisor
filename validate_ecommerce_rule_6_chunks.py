import json
import re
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

with open(SOURCE_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

with open(CHUNK_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

rule = next(r for r in rules if r["rule_number"] == 6)

original = rule["full_text"]

# Reconstruct the original text from chunks.
reconstructed = "\n".join(
    chunk["text"] for chunk in chunks
)

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()

# Checks
checks = {
    "Exactly 8 chunks": len(chunks) == 8,

    "Unique chunk IDs": len({
        c["chunk_id"] for c in chunks
    }) == len(chunks),

    "Correct Rule 6 references": all(
        c["rule_number"] == 6
        and c["chunk_id"].startswith("ECOM_2020_R06_")
        for c in chunks
    ),

    "No empty chunks": all(
        c["text"].strip() for c in chunks
    ),

    "Word count preserved":
        len(original.split()) == len(reconstructed.split()),

    "Text preservation":
        normalize(original) == normalize(reconstructed),

    "Force majeure proviso preserved":
        "Provided that in the case of late delivery"
        in reconstructed
        and "force majeure" in reconstructed,

    "All clauses (a)-(i) preserved": all(
        re.search(
            rf"(?m)^\({letter}\)",
            reconstructed
        )
        for letter in "abcdefghi"
    )
}

print("E-COMMERCE RULE 6 CHUNK VALIDATION")
print("=" * 65)

print(f"Original words: {len(original.split())}")
print(f"Reconstructed words: {len(reconstructed.split())}")
print(f"Original characters: {len(original)}")
print(f"Reconstructed characters: {len(reconstructed)}")

print(f"\nTotal chunks: {len(chunks)}")

for name, passed in checks.items():
    print(f"{name}: {passed}")

print("\nVALIDATION RESULT")

if all(checks.values()):
    print("RULE 6 CHUNK VALIDATION PASSED")
else:
    print("RULE 6 CHUNK VALIDATION FAILED")
    raise AssertionError("One or more validation checks failed.")