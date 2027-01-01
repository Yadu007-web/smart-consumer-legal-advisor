import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

SOURCE_FILE = CHUNKS_DIR / "all_legal_chunks_section_2_integrated.json"
SECTION_38_FILE = CHUNKS_DIR / "consumer_protection_act_section_38_chunks.json"
OUTPUT_FILE = CHUNKS_DIR / "all_legal_chunks_section_38_integrated.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


source = load_json(SOURCE_FILE)
section_38 = load_json(SECTION_38_FILE)
integrated = load_json(OUTPUT_FILE)

# Identify original Section 38 chunk
original_section_38 = [
    chunk for chunk in source
    if chunk["chunk_id"] == "CPA_2019_S038"
]

# Identify Section 38 replacement chunks
integrated_section_38 = [
    chunk for chunk in integrated
    if chunk["chunk_id"].startswith("CPA_2019_S038_")
]

# Identify all chunks other than Section 38
source_others = [
    chunk for chunk in source
    if chunk["chunk_id"] != "CPA_2019_S038"
]

integrated_others = [
    chunk for chunk in integrated
    if not chunk["chunk_id"].startswith("CPA_2019_S038")
]

print("SECTION 38 INTEGRATION VALIDATION")
print("=" * 55)

print("Original Section 38 chunks:", len(original_section_38))
print("Replacement Section 38 chunks:", len(integrated_section_38))
print("Expected unchanged chunks:", len(source_others))
print("Actual unchanged chunks:", len(integrated_others))

assert len(original_section_38) == 1
assert len(section_38) == 15
assert len(integrated_section_38) == 15

# Check unchanged chunks
assert source_others == integrated_others
print("\nUnchanged chunks preserved: True")

# Check replacement chunks
assert integrated_section_38 == section_38
print("Section 38 replacement matches source: True")

# Check IDs
ids = [chunk["chunk_id"] for chunk in integrated]

assert len(ids) == len(set(ids))
print("Unique chunk IDs: True")

# Check total count
assert len(integrated) == 187
print("Total chunk count correct: True")

# Check section references
assert all(
    chunk["section_number"] == 38
    for chunk in integrated_section_38
)
print("Section references correct: True")

print("\nVALIDATION RESULT")
print("SECTION 38 INTEGRATION PASSED")