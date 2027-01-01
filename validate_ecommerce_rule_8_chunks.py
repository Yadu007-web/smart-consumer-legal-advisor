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
    CHUNK_DIR / "consumer_protection_ecommerce_rule_8_chunks.json"
)


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


with open(SOURCE_FILE, "r", encoding="utf-8") as f:
    rules = json.load(f)

with open(CHUNK_FILE, "r", encoding="utf-8") as f:
    chunks = json.load(f)

original = next(r for r in rules if r["rule_number"] == 8)

original_text = normalize(original["full_text"])
chunk_text = normalize(chunks[0]["text"])

checks = {
    "Exactly 1 chunk": len(chunks) == 1,

    "Correct chunk ID":
        chunks[0]["chunk_id"] == "ECOM_2020_R08",

    "Correct Rule 8 reference":
        chunks[0]["rule_number"] == 8,

    "Correct rule title":
        chunks[0]["rule_title"] == original["rule_title"],

    "No empty chunk":
        bool(chunks[0]["text"].strip()),

    "Heading preserved":
        chunk_text.startswith("8."),

    "Act reference preserved":
        "Consumer Protection Act, 2019 (35 of 2019)"
        in chunk_text,

    "Violation provision preserved":
        "any violation of the provisions of these rules"
        in chunk_text,

    "Word count preserved":
        len(original["full_text"].split())
        == len(chunks[0]["text"].split()),

    "Text preservation":
        original_text == chunk_text
}

print("E-COMMERCE RULE 8 CHUNK VALIDATION")
print("=" * 65)

print(f"Original words: {len(original['full_text'].split())}")
print(f"Chunk words: {len(chunks[0]['text'].split())}")
print(f"Total chunks: {len(chunks)}")

for name, result in checks.items():
    print(f"{name}: {result}")

print("\nVALIDATION RESULT")

if all(checks.values()):
    print("RULE 8 CHUNK VALIDATION PASSED")
else:
    print("RULE 8 CHUNK VALIDATION FAILED")
    raise AssertionError("Rule 8 validation failed.")