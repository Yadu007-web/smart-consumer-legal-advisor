import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MASTER_FILE = BASE_DIR / "data/knowledge_base/chunks/all_legal_chunks.json"

INTEGRATED_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_2_integrated.json"
)

SECTION_2_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_act_section_2_chunks.json"
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


original = load_json(MASTER_FILE)
integrated = load_json(INTEGRATED_FILE)
section_2 = load_json(SECTION_2_FILE)

original_other = {
    c["chunk_id"]: c
    for c in original
    if c["chunk_id"] != "CPA_2019_S002"
}

integrated_other = {
    c["chunk_id"]: c
    for c in integrated
    if not c["chunk_id"].startswith("CPA_2019_S002_")
}

integrated_section_2 = [
    c for c in integrated
    if c["chunk_id"].startswith("CPA_2019_S002_")
]

expected_section_2_ids = {
    c["chunk_id"] for c in section_2
}

actual_section_2_ids = {
    c["chunk_id"] for c in integrated_section_2
}

# Check all non-Section 2 chunks remain unchanged.
unchanged = original_other == integrated_other

# Check Section 2 replacement.
section_2_correct = expected_section_2_ids == actual_section_2_ids

# Check total IDs.
all_ids = [c["chunk_id"] for c in integrated]
unique_ids = len(all_ids) == len(set(all_ids))

# Check total count.
correct_count = len(integrated) == 173

print("INTEGRATED KNOWLEDGE BASE VALIDATION")
print("=" * 55)

print(f"Original non-Section 2 chunks: {len(original_other)}")
print(f"Integrated non-Section 2 chunks: {len(integrated_other)}")
print(f"Non-Section 2 chunks unchanged: {unchanged}")

print(f"\nExpected Section 2 chunks: {len(section_2)}")
print(f"Actual Section 2 chunks: {len(integrated_section_2)}")
print(f"Section 2 IDs correct: {section_2_correct}")

print(f"\nTotal chunks: {len(integrated)}")
print(f"Unique IDs: {unique_ids}")
print(f"Correct total count: {correct_count}")

print("\nFINAL RESULT")

if all([unchanged, section_2_correct, unique_ids, correct_count]):
    print("VALIDATION PASSED")
else:
    print("VALIDATION FAILED")