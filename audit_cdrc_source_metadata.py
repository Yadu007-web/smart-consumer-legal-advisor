import json
from pathlib import Path
from collections import defaultdict

file = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_chunks_refined.json"
)

records = json.loads(file.read_text(encoding="utf-8"))

print("=" * 75)
print("CDRC SOURCE-PAGE METADATA AUDIT")
print("=" * 75)

groups = defaultdict(list)

for r in records:
    rule = r.get("rule_number", "Schedule/Other")
    groups[rule].append(r)

print("\n1. PAGE RANGES BY RULE")

for rule in sorted(
    groups,
    key=lambda x: (isinstance(x, str), x)
):
    pages = []

    for r in groups[rule]:
        source_pages = r.get("source_pages", {})
        start = source_pages.get("start_page")
        end = source_pages.get("end_page")

        pages.append((start, end))

    print(f"\nRule {rule}:")
    print("  Chunks:", len(groups[rule]))
    print("  Recorded page ranges:", sorted(set(pages), key=str))

print("\n2. SAMPLE CHUNK METADATA")

for cid in [
    "CDRC_2020_R001_C01",
    "CDRC_2020_R002_DA_F",
    "CDRC_2020_R007_S01",
    "CDRC_2020_R007_FEE_DISTRICT",
    "CDRC_2020_R009_C01",
    "CDRC_2020_R010_C01",
    "CDRC_2020_R012_C01",
    "CDRC_2020_R014_C03",
    "CDRC_2020_SCHEDULE_I_S01"
]:
    r = next((x for x in records if x["chunk_id"] == cid), None)

    if r:
        print("\n", cid)
        print("  Source pages:", r.get("source_pages"))
        print("  Source document:", r.get("source_document"))
        print("  Version:", r.get("source_version"))
        print("  Notification:", r.get("notification_number"))

print("\n3. TOKEN COUNT")
print("Total chunks:", len(records))
print("Largest chunk:", max(r["token_count"] for r in records))
print("Over 240 tokens:", sum(r["token_count"] > 240 for r in records))

print("\nMETADATA AUDIT COMPLETE")
