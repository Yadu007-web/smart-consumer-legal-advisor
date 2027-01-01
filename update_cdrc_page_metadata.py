import json
import shutil
from pathlib import Path

file = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_chunks_refined.json"
)

backup = file.with_name(
    "cdrc_rules_2020_chunks_pre_page_metadata_backup.json"
)

if not file.exists():
    raise FileNotFoundError(file)

if not backup.exists():
    shutil.copy2(file, backup)

records = json.loads(file.read_text(encoding="utf-8"))

rule_pages = {
    1: (9, 9),
    2: (9, 10),
    3: (10, 10),
    4: (10, 10),
    5: (10, 10),
    6: (10, 10),
    7: (10, 11),
    8: (11, 11),
    9: (11, 11),
    10: (11, 12),
    11: (12, 12),
    12: (12, 13),
    13: (13, 13),
    14: (13, 14),
    15: (14, 14),
    16: (14, 14),
    17: (14, 14),
    18: (14, 14),
}

schedule_pages = {
    1: (14, 15),
    2: (15, 15),
    3: (15, 16),
    4: (16, 16),
}

updated = 0

for record in records:
    cid = record["chunk_id"]

    if cid.startswith("CDRC_2020_SCHEDULE_I_S"):
        section = int(cid.rsplit("S", 1)[1])

        if section not in schedule_pages:
            raise ValueError(f"Unknown Schedule I section: {cid}")

        start, end = schedule_pages[section]

    else:
        rule = record.get("rule_number")

        if rule not in rule_pages:
            raise ValueError(f"Unknown rule number in {cid}: {rule}")

        start, end = rule_pages[rule]

    record["source_pages"] = {
        "start_page": start,
        "end_page": end
    }

    updated += 1

if updated != 56:
    raise ValueError(f"Expected 56 updates, got {updated}")

file.write_text(
    json.dumps(records, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 70)
print("CDRC SOURCE-PAGE METADATA UPDATE")
print("=" * 70)
print("Chunks updated:", updated)

for record in records:
    print(
        record["chunk_id"],
        "->",
        record["source_pages"]
    )

print("\nBackup:", backup)
print("Output:", file)
print("PAGE METADATA UPDATE COMPLETE")
