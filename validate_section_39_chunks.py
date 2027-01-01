import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

SOURCE_FILE = CHUNKS_DIR / "all_legal_chunks_section_101_integrated.json"
OUTPUT_FILE = CHUNKS_DIR / "consumer_protection_act_section_39_chunks.json"

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

source = load_json(SOURCE_FILE)
generated = load_json(OUTPUT_FILE)

original = next(
    c for c in source
    if c["chunk_id"] == "CPA_2019_S039"
)

# Reconstruct the original text from generated chunks.
# The heading and subsection (1) introduction are in chunk 1.
reconstructed = "\n".join(
    chunk["text"] for chunk in generated
)

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()

print("SECTION 39 CHUNK VALIDATION")
print("=" * 60)

print("Original words:", len(original["text"].split()))
print("Reconstructed words:", len(reconstructed.split()))

print("Original characters:", len(original["text"]))
print("Reconstructed characters:", len(reconstructed))

ids = [c["chunk_id"] for c in generated]

print("\nTotal chunks:", len(generated))
print("Unique chunk IDs:", len(ids) == len(set(ids)))

text_preserved = (
    normalize(original["text"]) ==
    normalize(reconstructed)
)

print("Text preservation:", text_preserved)

print(
    "All chunks reference Section 39:",
    all(c["section_number"] == 39 for c in generated)
)

print(
    "No empty chunks:",
    all(c["text"].strip() for c in generated)
)

print(
    "All required metadata present:",
    all(
        all(field in chunk for field in [
            "chunk_id",
            "chunk_type",
            "section_number",
            "section_title",
            "text",
            "source_document",
            "source_version",
            "source_pages"
        ])
        for chunk in generated
    )
)

assert len(generated) == 7
assert len(ids) == len(set(ids))
assert text_preserved
assert all(c["section_number"] == 39 for c in generated)
assert all(c["text"].strip() for c in generated)

print("\nVALIDATION RESULT")
print("SECTION 39 CHUNK VALIDATION PASSED")