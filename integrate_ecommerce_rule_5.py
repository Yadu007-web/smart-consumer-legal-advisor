import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CHUNK_DIR = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
)

INPUT_FILE = (
    CHUNK_DIR / "all_legal_chunks_rule_4_integrated.json"
)

REPLACEMENT_FILE = (
    CHUNK_DIR / "consumer_protection_ecommerce_rule_5_chunks.json"
)

OUTPUT_FILE = (
    CHUNK_DIR / "all_legal_chunks_rule_5_integrated.json"
)

# --------------------------------------------------
# LOAD FILES
# --------------------------------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    original_chunks = json.load(file)

with open(REPLACEMENT_FILE, "r", encoding="utf-8") as file:
    replacement_chunks = json.load(file)

# --------------------------------------------------
# VALIDATE INPUTS
# --------------------------------------------------

target_id = "ECOM_2020_R05"

existing = [
    chunk for chunk in original_chunks
    if chunk["chunk_id"] == target_id
]

if len(existing) != 1:
    raise ValueError(
        f"Expected exactly one original Rule 5 chunk, found {len(existing)}"
    )

if len(replacement_chunks) != 7:
    raise ValueError(
        f"Expected 7 replacement chunks, found {len(replacement_chunks)}"
    )

replacement_ids = [
    chunk["chunk_id"] for chunk in replacement_chunks
]

if len(replacement_ids) != len(set(replacement_ids)):
    raise ValueError("Duplicate replacement chunk IDs detected.")

if not all(
    chunk_id.startswith("ECOM_2020_R05_")
    for chunk_id in replacement_ids
):
    raise ValueError("Invalid replacement chunk IDs.")

# --------------------------------------------------
# INTEGRATE
# --------------------------------------------------

integrated_chunks = []
inserted = False

for chunk in original_chunks:

    if chunk["chunk_id"] == target_id:
        integrated_chunks.extend(replacement_chunks)
        inserted = True
    else:
        integrated_chunks.append(chunk)

if not inserted:
    raise ValueError("Original Rule 5 chunk was not found.")

# --------------------------------------------------
# CHECK UNIQUE IDS
# --------------------------------------------------

all_ids = [
    chunk["chunk_id"]
    for chunk in integrated_chunks
]

if len(all_ids) != len(set(all_ids)):
    raise ValueError("Duplicate IDs found after integration.")

# --------------------------------------------------
# SAVE OUTPUT
# --------------------------------------------------

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        integrated_chunks,
        file,
        indent=4,
        ensure_ascii=False
    )

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("E-COMMERCE RULE 5 INTEGRATION COMPLETE")
print("=" * 60)

print(f"Previous chunks: {len(original_chunks)}")
print(f"Rule 5 replacement chunks: {len(replacement_chunks)}")
print(f"New total chunks: {len(integrated_chunks)}")
print(f"Unique IDs: {len(set(all_ids))}")
print(f"Output: {OUTPUT_FILE}")