import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "cdrc_rules_2020_chunks_refined.json"
)

records = json.loads(FILE.read_text(encoding="utf-8"))

targets = [
    "CDRC_2020_R007_S01",
    "CDRC_2020_R007_S02",
    "CDRC_2020_R007_FEE_DISTRICT",
    "CDRC_2020_R007_FEE_STATE",
    "CDRC_2020_R007_FEE_NATIONAL",
    "CDRC_2020_SCHEDULE_I_S01",
    "CDRC_2020_SCHEDULE_I_S02",
    "CDRC_2020_SCHEDULE_I_S03",
    "CDRC_2020_SCHEDULE_I_S04",
]

lookup = {r["chunk_id"]: r for r in records}

print("=" * 85)
print("REFINED RULE 7 AND SCHEDULE I CONTENT AUDIT")
print("=" * 85)

for chunk_id in targets:
    record = lookup.get(chunk_id)

    if not record:
        print("\nMISSING:", chunk_id)
        continue

    print("\n" + "-" * 85)
    print(record["chunk_id"])
    print("Tokens:", record["token_count"])
    print("Source pages:", record["source_pages"])
    print("-" * 85)
    print(record["text"])

print("\n" + "=" * 85)
print("CONTENT AUDIT COMPLETE")
print("=" * 85)
