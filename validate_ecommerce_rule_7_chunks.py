import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CHUNK_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

SOURCE_FILE = (
    BASE_DIR / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

CHUNK_FILE = (
    CHUNK_DIR / "consumer_protection_ecommerce_rule_7_chunks.json"
)


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


with open(SOURCE_FILE, "r", encoding="utf-8") as f:
    rules = json.load(f)

with open(CHUNK_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

original = next(
    r for r in rules if r["rule_number"] == 7
)

original_text = original["full_text"]

# Reconstruct all chunks in their original order.
reconstructed = "\n".join(
    chunk["text"] for chunk in chunks
)

checks = {
    "Exactly 7 chunks":
        len(chunks) == 7,

    "Unique chunk IDs":
        len({c["chunk_id"] for c in chunks}) == 7,

    "Correct Rule 7 references":
        all(
            c["chunk_id"].startswith("ECOM_2020_R07_")
            and c["rule_number"] == 7
            for c in chunks
        ),

    "No empty chunks":
        all(c["text"].strip() for c in chunks),

    "Rule 7 heading preserved":
        "7. Duties and liabilities of inventory e-commerce entities"
        in chunks[0]["text"],

    "All clauses (a)-(f) preserved":
        all(
            re.search(rf"\({letter}\)", reconstructed)
            for letter in "abcdef"
        ),

    "Force majeure proviso preserved":
        "force majeure" in reconstructed.lower(),

    "All sub-rules preserved":
        all(
            re.search(rf"\({number}\)", reconstructed)
            for number in range(1, 6)
        ),

    "Word count preserved":
        len(original_text.split())
        == sum(len(c["text"].split()) for c in chunks),

    "Text preservation":
        normalize(original_text) == normalize(reconstructed)
}

print("E-COMMERCE RULE 7 CHUNK VALIDATION")
print("=" * 65)

print(f"Original words: {len(original_text.split())}")
print(
    "Reconstructed chunk words:",
    sum(len(c["text"].split()) for c in chunks)
)
print(f"Total chunks: {len(chunks)}")

print()

for name, result in checks.items():
    print(f"{name}: {result}")

print("\nVALIDATION RESULT")

if all(checks.values()):
    print("RULE 7 CHUNK VALIDATION PASSED")
else:
    print("RULE 7 CHUNK VALIDATION FAILED")
    raise AssertionError("Rule 7 chunk validation failed.")