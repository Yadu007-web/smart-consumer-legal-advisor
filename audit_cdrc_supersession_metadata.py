from pathlib import Path
import json

FILE = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

chunks = json.loads(FILE.read_text(encoding="utf-8"))

by_id = {c["chunk_id"]: c for c in chunks}

passed = 0
failed = 0


def check(description, condition):
    global passed, failed

    status = "PASS" if condition else "FAIL"
    print(f"{description}: {status}")

    if condition:
        passed += 1
    else:
        failed += 1


print("=" * 75)
print("CDRC SUPERSESSION METADATA VALIDATION")
print("=" * 75)

# --------------------------------------------------
# 1. Check all referenced IDs exist
# --------------------------------------------------

missing_references = []

for chunk in chunks:
    for field in ["supersedes", "superseded_by"]:
        for reference in chunk.get(field, []):
            if reference not in by_id:
                missing_references.append(
                    (chunk["chunk_id"], field, reference)
                )

check(
    "All supersession references exist",
    len(missing_references) == 0
)

if missing_references:
    print(missing_references)

# --------------------------------------------------
# 2. Check original 2020 fee tables
# --------------------------------------------------

original_ids = [
    "CDRC_2020_R007_FEE_DISTRICT",
    "CDRC_2020_R007_FEE_STATE",
    "CDRC_2020_R007_FEE_NATIONAL",
]

amendment_2022_ids = [
    "CDRC_AMENDMENT_2022_FEE_DISTRICT",
    "CDRC_AMENDMENT_2022_FEE_STATE",
    "CDRC_AMENDMENT_2022_FEE_NATIONAL",
]

amendment_2023_ids = [
    "CDRC_AMENDMENT_2023_FEE_R01_R05",
    "CDRC_AMENDMENT_2023_FEE_R06_R11",
]

check(
    "Original 2020 tables marked historical",
    all(
        by_id[i].get("version_status") == "historical_superseded"
        for i in original_ids
    )
)

check(
    "Original tables point to 2022 amendment",
    all(
        set(by_id[i].get("superseded_by", []))
        == set(amendment_2022_ids)
        for i in original_ids
    )
)

# --------------------------------------------------
# 3. Check 2022 fee tables
# --------------------------------------------------

check(
    "2022 tables marked historical",
    all(
        by_id[i].get("version_status") == "historical_superseded"
        for i in amendment_2022_ids
    )
)

check(
    "2022 tables point back to original 2020 tables",
    all(
        set(by_id[i].get("supersedes", []))
        == set(original_ids)
        for i in amendment_2022_ids
    )
)

check(
    "2022 tables point forward to 2023 tables",
    all(
        set(by_id[i].get("superseded_by", []))
        == set(amendment_2023_ids)
        for i in amendment_2022_ids
    )
)

# --------------------------------------------------
# 4. Check 2023 fee tables
# --------------------------------------------------

check(
    "2023 tables marked latest in collection",
    all(
        by_id[i].get("version_status") == "latest_in_collection"
        for i in amendment_2023_ids
    )
)

check(
    "2023 tables point back to 2022 tables",
    all(
        set(by_id[i].get("supersedes", []))
        == set(amendment_2022_ids)
        for i in amendment_2023_ids
    )
)

# --------------------------------------------------
# 5. Ensure unrelated chunks are not superseded
# --------------------------------------------------

fee_table_ids = set(
    original_ids + amendment_2022_ids + amendment_2023_ids
)

unrelated = [
    c for c in chunks
    if c["chunk_id"] not in fee_table_ids
]

check(
    "Unrelated chunks have no supersession status",
    all(
        "version_status" not in c
        and "supersedes" not in c
        and "superseded_by" not in c
        for c in unrelated
    )
)

# --------------------------------------------------
# 6. Check collection integrity
# --------------------------------------------------

check("Total chunks remain 63", len(chunks) == 63)

check(
    "Chunk IDs remain unique",
    len(by_id) == len(chunks)
)

check(
    "No empty legal text",
    all(c.get("text", "").strip() for c in chunks)
)

print("\n" + "=" * 75)
print("FINAL SUMMARY")
print("=" * 75)

print("Passed:", passed)
print("Failed:", failed)

if failed == 0:
    print("\nSUPERSESSION VALIDATION: PASS")
else:
    print("\nSUPERSESSION VALIDATION: FAIL")