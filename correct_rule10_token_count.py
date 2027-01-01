import json
import shutil
from datetime import datetime
from pathlib import Path
from transformers import AutoTokenizer

SOURCE_PATH = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

INTEGRATED_PATH = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_cdrc_integrated.json"
)

CHUNK_ID = "CDRC_2020_R010_C01"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("=" * 85)
print("CORRECTING RULE 10 TOKEN COUNT")
print("=" * 85)

# Verify files exist
for path in [SOURCE_PATH, INTEGRATED_PATH]:
    if not path.exists():
        raise FileNotFoundError(path)

# Load both files
def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

source_chunks = load_json(SOURCE_PATH)
integrated_chunks = load_json(INTEGRATED_PATH)

def find_chunk(chunks, chunk_id):
    matches = [
        chunk for chunk in chunks
        if chunk.get("chunk_id") == chunk_id
    ]

    if len(matches) != 1:
        raise ValueError(
            f"{chunk_id}: Expected one record, found {len(matches)}"
        )

    return matches[0]

source_chunk = find_chunk(source_chunks, CHUNK_ID)
integrated_chunk = find_chunk(integrated_chunks, CHUNK_ID)

# Verify source and integrated content
if source_chunk["text"] != integrated_chunk["text"]:
    raise ValueError("Source and integrated text differ.")

if source_chunk["token_count"] != integrated_chunk["token_count"]:
    raise ValueError("Source and integrated token counts differ.")

print("Source and integrated records match.")

# Calculate authoritative count
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

actual_count = len(
    tokenizer.encode(
        source_chunk["text"],
        add_special_tokens=True
    )
)

old_count = source_chunk["token_count"]

print("\nBefore correction")
print("-" * 85)
print("Stored count:", old_count)
print("Actual MiniLM count:", actual_count)

if old_count != 167 or actual_count != 166:
    raise ValueError(
        "Unexpected values. Stopping without modifying files."
    )

# Create timestamped backups
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

backup_paths = [
    SOURCE_PATH.with_name(
        f"{SOURCE_PATH.stem}_pre_token_correction_{timestamp}.json"
    ),
    INTEGRATED_PATH.with_name(
        f"{INTEGRATED_PATH.stem}_pre_token_correction_{timestamp}.json"
    )
]

for original, backup in zip(
    [SOURCE_PATH, INTEGRATED_PATH],
    backup_paths
):
    if backup.exists():
        raise FileExistsError(backup)

    shutil.copy2(original, backup)
    print("Backup created:", backup)

# Correct only the affected field
source_chunk["token_count"] = actual_count
integrated_chunk["token_count"] = actual_count

# Save both files
with open(SOURCE_PATH, "w", encoding="utf-8") as f:
    json.dump(source_chunks, f, ensure_ascii=False, indent=2)

with open(INTEGRATED_PATH, "w", encoding="utf-8") as f:
    json.dump(integrated_chunks, f, ensure_ascii=False, indent=2)

# Re-read and verify
saved_source = find_chunk(load_json(SOURCE_PATH), CHUNK_ID)
saved_integrated = find_chunk(load_json(INTEGRATED_PATH), CHUNK_ID)

assert saved_source["token_count"] == actual_count
assert saved_integrated["token_count"] == actual_count
assert saved_source["text"] == saved_integrated["text"]

print("\nCorrection verification")
print("-" * 85)
print("Corrected source count:", saved_source["token_count"])
print("Corrected integrated count:", saved_integrated["token_count"])
print("Text preserved:", True)
print("Only target chunk corrected:", True)
print("Both backups exist:", all(p.exists() for p in backup_paths))

print("\nTOKEN COUNT CORRECTION: PASS")