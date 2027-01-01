from pathlib import Path
import json
import shutil

FILE = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

BACKUP = FILE.with_name(
    "cdrc_rules_2020_with_amendments_pre_supersession_backup.json"
)

if not BACKUP.exists():
    shutil.copy2(FILE, BACKUP)
    print("Backup created:", BACKUP)

chunks = json.loads(FILE.read_text(encoding="utf-8"))

by_id = {c["chunk_id"]: c for c in chunks}

# Original 2020 fee table chunks
original_ids = [
    "CDRC_2020_R007_FEE_DISTRICT",
    "CDRC_2020_R007_FEE_STATE",
    "CDRC_2020_R007_FEE_NATIONAL",
]

# 2022 replacement table chunks
amendment_2022_ids = [
    "CDRC_AMENDMENT_2022_FEE_DISTRICT",
    "CDRC_AMENDMENT_2022_FEE_STATE",
    "CDRC_AMENDMENT_2022_FEE_NATIONAL",
]

# 2023 replacement table chunks
amendment_2023_ids = [
    "CDRC_AMENDMENT_2023_FEE_R01_R05",
    "CDRC_AMENDMENT_2023_FEE_R06_R11",
]

# --------------------------------------------------
# Original 2020 table
# --------------------------------------------------

for chunk_id in original_ids:
    chunk = by_id[chunk_id]

    chunk["version_status"] = "historical_superseded"
    chunk["superseded_by"] = amendment_2022_ids.copy()

# --------------------------------------------------
# 2022 replacement table
# --------------------------------------------------

for chunk_id in amendment_2022_ids:
    chunk = by_id[chunk_id]

    chunk["version_status"] = "historical_superseded"
    chunk["supersedes"] = original_ids.copy()
    chunk["superseded_by"] = amendment_2023_ids.copy()

# --------------------------------------------------
# 2023 replacement table
# --------------------------------------------------

for chunk_id in amendment_2023_ids:
    chunk = by_id[chunk_id]

    chunk["version_status"] = "latest_in_collection"
    chunk["supersedes"] = amendment_2022_ids.copy()

# --------------------------------------------------
# Validation
# --------------------------------------------------

assert len(chunks) == 63

for chunk_id in original_ids:
    chunk = by_id[chunk_id]

    assert chunk["version_status"] == "historical_superseded"
    assert set(chunk["superseded_by"]) == set(amendment_2022_ids)

for chunk_id in amendment_2022_ids:
    chunk = by_id[chunk_id]

    assert chunk["version_status"] == "historical_superseded"
    assert set(chunk["supersedes"]) == set(original_ids)
    assert set(chunk["superseded_by"]) == set(amendment_2023_ids)

for chunk_id in amendment_2023_ids:
    chunk = by_id[chunk_id]

    assert chunk["version_status"] == "latest_in_collection"
    assert set(chunk["supersedes"]) == set(amendment_2022_ids)

# Preserve all legal text
assert all(
    isinstance(c["text"], str) and c["text"].strip()
    for c in chunks
)

# Save
FILE.write_text(
    json.dumps(chunks, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("CDRC SUPERSESSION METADATA")
print("=" * 70)

print("Original 2020 fee tables: historical_superseded")
print("2022 fee tables: historical_superseded")
print("2023 fee tables: latest_in_collection")

print("\nOriginal → 2022 → 2023 relationships: PASS")
print("All 63 chunks retained: PASS")
print("Legal text preserved: PASS")

print("\nSUPERSESSION METADATA COMPLETE")