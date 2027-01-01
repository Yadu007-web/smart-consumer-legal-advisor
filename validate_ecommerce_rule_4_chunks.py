import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

SOURCE_FILE = CHUNKS_DIR / "all_legal_chunks_section_39_integrated.json"
OUTPUT_FILE = CHUNKS_DIR / "consumer_protection_ecommerce_rule_4_chunks.json"

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

source = load_json(SOURCE_FILE)
generated = load_json(OUTPUT_FILE)

original = next(
    c for c in source
    if c["chunk_id"] == "ECOM_2020_R04"
)

reconstructed = "\n".join(
    c["text"] for c in generated
)

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()

text_preserved = (
    normalize(original["text"]) ==
    normalize(reconstructed)
)

ids = [c["chunk_id"] for c in generated]

print("E-COMMERCE RULE 4 CHUNK VALIDATION")
print("=" * 65)

print("Original words:", len(original["text"].split()))
print("Reconstructed words:", len(reconstructed.split()))

print("Original characters:", len(original["text"]))
print("Reconstructed characters:", len(reconstructed))

print("\nTotal chunks:", len(generated))
print("Unique chunk IDs:", len(ids) == len(set(ids)))
print("Text preservation:", text_preserved)

print(
    "Correct rule references:",
    all(c["rule_number"] == 4 for c in generated)
)

print(
    "No empty chunks:",
    all(c["text"].strip() for c in generated)
)

assert len(generated) == 8
assert len(ids) == len(set(ids))
assert text_preserved
assert all(c["rule_number"] == 4 for c in generated)
assert all(c["text"].strip() for c in generated)

print("\nVALIDATION RESULT")
print("RULE 4 CHUNK VALIDATION PASSED")