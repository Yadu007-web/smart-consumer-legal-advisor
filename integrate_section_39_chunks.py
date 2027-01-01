import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

INPUT_FILE = CHUNKS_DIR / "all_legal_chunks_section_101_integrated.json"

SECTION_FILE = (
    CHUNKS_DIR / "consumer_protection_act_section_39_chunks.json"
)

OUTPUT_FILE = (
    CHUNKS_DIR / "all_legal_chunks_section_39_integrated.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    existing = json.load(file)

with open(SECTION_FILE, "r", encoding="utf-8") as file:
    replacement = json.load(file)

integrated = []

for chunk in existing:
    if chunk["chunk_id"] == "CPA_2019_S039":
        integrated.extend(replacement)
    else:
        integrated.append(chunk)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(integrated, file, indent=4, ensure_ascii=False)

ids = [chunk["chunk_id"] for chunk in integrated]

print("SECTION 39 INTEGRATION COMPLETE")
print("=" * 60)
print("Previous chunks:", len(existing))
print("Section 39 replacement chunks:", len(replacement))
print("New total chunks:", len(integrated))
print("Unique IDs:", len(ids) == len(set(ids)))
print("Output:", OUTPUT_FILE)

assert len(ids) == len(set(ids))