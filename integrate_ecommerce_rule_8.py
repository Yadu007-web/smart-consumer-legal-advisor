import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CHUNK_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

MASTER_FILE = CHUNK_DIR / "all_legal_chunks_rule_7_integrated.json"

RULE_FILE = CHUNK_DIR / "consumer_protection_ecommerce_rule_8_chunks.json"

OUTPUT_FILE = CHUNK_DIR / "all_legal_chunks_rule_8_integrated.json"

TARGET_ID = "ECOM_2020_R08"

with open(MASTER_FILE, "r", encoding="utf-8") as f:
    master_chunks = json.load(f)

with open(RULE_FILE, "r", encoding="utf-8") as f:
    replacement_chunks = json.load(f)

if len(replacement_chunks) != 1:
    raise ValueError("Expected exactly one replacement chunk for Rule 8.")

if replacement_chunks[0]["chunk_id"] != TARGET_ID:
    raise ValueError("Replacement chunk ID is incorrect.")

matching_chunks = [
    chunk for chunk in master_chunks
    if chunk["chunk_id"] == TARGET_ID
]

if len(matching_chunks) != 1:
    raise ValueError(
        f"Expected exactly one original Rule 8 chunk, found {len(matching_chunks)}."
    )

integrated_chunks = []

for chunk in master_chunks:
    if chunk["chunk_id"] == TARGET_ID:
        integrated_chunks.extend(replacement_chunks)
    else:
        integrated_chunks.append(chunk)

# Validate before writing
ids = [chunk["chunk_id"] for chunk in integrated_chunks]

if len(ids) != len(set(ids)):
    raise ValueError("Duplicate chunk IDs detected.")

if any(not chunk.get("text", "").strip() for chunk in integrated_chunks):
    raise ValueError("Empty chunk detected.")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(integrated_chunks, f, ensure_ascii=False, indent=2)

print("E-COMMERCE RULE 8 INTEGRATION COMPLETE")
print("=" * 60)
print(f"Previous chunks: {len(master_chunks)}")
print(f"Rule 8 replacement chunks: {len(replacement_chunks)}")
print(f"New total chunks: {len(integrated_chunks)}")
print(f"Unique IDs: {len(set(ids))}")
print(f"Output: {OUTPUT_FILE}")