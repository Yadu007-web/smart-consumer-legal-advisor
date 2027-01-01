import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
    / "all_legal_chunks_section_39_integrated.json"
)

REPLACEMENT_FILE = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_ecommerce_rule_4_chunks.json"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
    / "all_legal_chunks_rule_4_integrated.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    original_chunks = json.load(file)

with open(REPLACEMENT_FILE, "r", encoding="utf-8") as file:
    replacement_chunks = json.load(file)

target_id = "ECOM_2020_R04"

existing = [
    chunk for chunk in original_chunks
    if chunk["chunk_id"] == target_id
]

if len(existing) != 1:
    raise ValueError(
        f"Expected exactly one original Rule 4 chunk, found {len(existing)}"
    )

if len(replacement_chunks) != 8:
    raise ValueError(
        f"Expected 8 replacement chunks, found {len(replacement_chunks)}"
    )

if any(
    not chunk["chunk_id"].startswith("ECOM_2020_R04_")
    for chunk in replacement_chunks
):
    raise ValueError("Invalid replacement chunk IDs detected.")

if len({chunk["chunk_id"] for chunk in replacement_chunks}) != 8:
    raise ValueError("Duplicate replacement chunk IDs detected.")

integrated_chunks = []
inserted = False

for chunk in original_chunks:
    if chunk["chunk_id"] == target_id:
        integrated_chunks.extend(replacement_chunks)
        inserted = True
    else:
        integrated_chunks.append(chunk)

if not inserted:
    raise ValueError("Original Rule 4 chunk was not found.")

all_ids = [chunk["chunk_id"] for chunk in integrated_chunks]

if len(all_ids) != len(set(all_ids)):
    raise ValueError("Duplicate IDs found after integration.")

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        integrated_chunks,
        file,
        indent=4,
        ensure_ascii=False
    )

print("E-COMMERCE RULE 4 INTEGRATION COMPLETE")
print("=" * 55)
print(f"Previous chunks: {len(original_chunks)}")
print(f"Rule 4 replacement chunks: {len(replacement_chunks)}")
print(f"New total chunks: {len(integrated_chunks)}")
print(f"Unique IDs: {len(set(all_ids))}")
print(f"Output: {OUTPUT_FILE}")