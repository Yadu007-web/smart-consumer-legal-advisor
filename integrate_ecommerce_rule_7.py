import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNK_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

INPUT_FILE = CHUNK_DIR / "all_legal_chunks_rule_6_integrated.json"

REPLACEMENT_FILE = (
    CHUNK_DIR / "consumer_protection_ecommerce_rule_7_chunks.json"
)

OUTPUT_FILE = CHUNK_DIR / "all_legal_chunks_rule_7_integrated.json"

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    original_chunks = json.load(f)

with open(REPLACEMENT_FILE, "r", encoding="utf-8") as f:
    replacement_chunks = json.load(f)

target_id = "ECOM_2020_R07"

existing = [
    c for c in original_chunks
    if c["chunk_id"] == target_id
]

if len(existing) != 1:
    raise ValueError(
        f"Expected exactly one original Rule 7 chunk, found {len(existing)}"
    )

if len(replacement_chunks) != 7:
    raise ValueError("Expected exactly 7 replacement chunks.")

replacement_ids = [
    c["chunk_id"] for c in replacement_chunks
]

if len(replacement_ids) != len(set(replacement_ids)):
    raise ValueError("Duplicate replacement IDs detected.")

if not all(
    chunk_id.startswith("ECOM_2020_R07_")
    for chunk_id in replacement_ids
):
    raise ValueError("Invalid Rule 7 replacement IDs.")

integrated_chunks = []
inserted = False

for chunk in original_chunks:
    if chunk["chunk_id"] == target_id:
        integrated_chunks.extend(replacement_chunks)
        inserted = True
    else:
        integrated_chunks.append(chunk)

if not inserted:
    raise ValueError("Original Rule 7 chunk not found.")

all_ids = [c["chunk_id"] for c in integrated_chunks]

if len(all_ids) != len(set(all_ids)):
    raise ValueError("Duplicate IDs after integration.")

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(
        integrated_chunks,
        f,
        indent=4,
        ensure_ascii=False
    )

print("E-COMMERCE RULE 7 INTEGRATION COMPLETE")
print("=" * 60)
print(f"Previous chunks: {len(original_chunks)}")
print(f"Rule 7 replacement chunks: {len(replacement_chunks)}")
print(f"New total chunks: {len(integrated_chunks)}")
print(f"Unique IDs: {len(set(all_ids))}")
print(f"Output: {OUTPUT_FILE}")