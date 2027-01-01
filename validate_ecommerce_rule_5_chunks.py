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
    / "consumer_protection_ecommerce_rule_5_chunks.json"
)

with open(SOURCE_FILE, "r", encoding="utf-8") as f:
    rules = json.load(f)

with open(CHUNK_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

source = next(
    r for r in rules if r["rule_number"] == 5
)

original_text = source["full_text"]
reconstructed_text = "".join(
    chunk["text"] for chunk in chunks
)

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()

checks = {
    "Correct chunk count": len(chunks) == 7,
    "Unique chunk IDs": len({
        c["chunk_id"] for c in chunks
    }) == len(chunks),
    "Text preservation": (
        normalize(original_text)
        == normalize(reconstructed_text)
    ),
    "Correct rule references": all(
        c["rule_number"] == 5 for c in chunks
    ),
    "No empty chunks": all(
        c["text"].strip() for c in chunks
    ),
    "Heading preserved": (
        "5. Liabilities of marketplace e-commerce entities."
        in chunks[0]["text"]
    ),
    "Clause (a) proviso preserved": (
        "Provided that" in chunks[2]["text"]
    ),
    "All clauses preserved": all(
        f"({letter})" in "".join(
            c["text"] for c in chunks
        )
        for letter in "abcdef"
    )
}

print("E-COMMERCE RULE 5 CHUNK VALIDATION")
print("=" * 65)

print(f"Original words: {len(original_text.split())}")
print(f"Reconstructed words: {len(reconstructed_text.split())}")
print(f"Original characters: {len(original_text)}")
print(f"Reconstructed characters: {len(reconstructed_text)}")

print(f"\nTotal chunks: {len(chunks)}")

for name, passed in checks.items():
    print(f"{name}: {passed}")

print("\nVALIDATION RESULT")

if all(checks.values()):
    print("CHUNK VALIDATION PASSED")
else:
    print("CHUNK VALIDATION FAILED")
    raise AssertionError("Rule 5 chunk validation failed.")