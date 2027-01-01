import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MASTER_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_2_integrated.json"
)

CHUNKS_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_act_section_38_chunks.json"
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


master = load_json(MASTER_FILE)
generated = load_json(CHUNKS_FILE)

original = next(
    c["text"] for c in master
    if c["chunk_id"] == "CPA_2019_S038"
)

# Reconstruct original section from generated chunks.
reconstructed = "\n".join(
    chunk["text"] for chunk in generated
)

original_ids = [c["chunk_id"] for c in generated]

print("=" * 60)
print("SECTION 38 CHUNK VALIDATION")
print("=" * 60)

print(f"Original words: {len(original.split())}")
print(f"Reconstructed words: {len(reconstructed.split())}")

print(f"\nOriginal characters: {len(original)}")
print(f"Reconstructed characters: {len(reconstructed)}")

print(f"\nTotal chunks: {len(generated)}")
print(f"Unique IDs: {len(set(original_ids)) == len(original_ids)}")

text_match = normalize(original) == normalize(reconstructed)

print(f"Text preservation: {text_match}")

# Check subsection coverage.
expected = set(range(1, 13))

actual = {
    chunk["subsection_number"]
    for chunk in generated
}

print(f"All subsections present: {expected == actual}")

# Check empty chunks.
empty_chunks = [
    c["chunk_id"] for c in generated
    if not c["text"].strip()
]

print(f"Empty chunks: {empty_chunks}")

# Check incorrect section references.
incorrect = [
    c["chunk_id"] for c in generated
    if c["section_number"] != 38
]

print(f"Incorrect section references: {incorrect}")

print("\nFINAL RESULT")

if (
    text_match
    and len(generated) == 15
    and len(set(original_ids)) == 15
    and expected == actual
    and not empty_chunks
    and not incorrect
):
    print("VALIDATION PASSED")
else:
    print("VALIDATION FAILED")