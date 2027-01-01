import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

SOURCE_FILE = CHUNKS_DIR / "all_legal_chunks_section_101_integrated.json"
SECTION_FILE = CHUNKS_DIR / "consumer_protection_act_section_39_chunks.json"
OUTPUT_FILE = CHUNKS_DIR / "all_legal_chunks_section_39_integrated.json"

def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

source = load_json(SOURCE_FILE)
section_39 = load_json(SECTION_FILE)
integrated = load_json(OUTPUT_FILE)

original = [
    c for c in source
    if c["chunk_id"] == "CPA_2019_S039"
]

integrated_section = [
    c for c in integrated
    if c["chunk_id"].startswith("CPA_2019_S039_")
]

source_others = [
    c for c in source
    if c["chunk_id"] != "CPA_2019_S039"
]

integrated_others = [
    c for c in integrated
    if not c["chunk_id"].startswith("CPA_2019_S039")
]

print("SECTION 39 INTEGRATION VALIDATION")
print("=" * 60)

print("Original Section 39 chunks:", len(original))
print("Replacement chunks:", len(integrated_section))
print("Expected unchanged chunks:", len(source_others))
print("Actual unchanged chunks:", len(integrated_others))

assert len(original) == 1
assert len(section_39) == 7
assert len(integrated_section) == 7

assert source_others == integrated_others
print("\nUnchanged chunks preserved: True")

assert integrated_section == section_39
print("Section 39 replacement matches source: True")

ids = [c["chunk_id"] for c in integrated]

assert len(ids) == len(set(ids))
print("Unique chunk IDs: True")

assert len(integrated) == 202
print("Total chunk count correct: True")

assert all(c["section_number"] == 39 for c in integrated_section)
print("Section references correct: True")

print("\nVALIDATION RESULT")
print("SECTION 39 INTEGRATION PASSED")