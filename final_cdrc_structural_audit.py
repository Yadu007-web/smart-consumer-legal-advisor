import json
from pathlib import Path
from collections import Counter

file = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_chunks_refined.json"
)

records = json.loads(file.read_text(encoding="utf-8"))

ids = [r["chunk_id"] for r in records]
rule_counts = Counter(
    r["rule_number"] for r in records
)

print("=" * 75)
print("FINAL CDRC COLLECTION STRUCTURAL AUDIT")
print("=" * 75)

print("\n1. COLLECTION")
print("Total chunks:", len(records))
print("Unique IDs:", len(ids) == len(set(ids)))
print("Empty chunks:", sum(not r["text"].strip() for r in records))
print("Chunks over 240 tokens:", sum(
    r["token_count"] > 240 for r in records
))

print("\n2. RULE COVERAGE")
for number in range(1, 19):
    print(f"Rule {number:02d}: {rule_counts[number]} chunks")

print("\n3. RULE 2 DEFINITIONS")
rule2 = " ".join(
    r["text"] for r in records
    if r["rule_number"] == 2
)

for letter in "abcdefghijkl":
    present = f"({letter})" in rule2
    print(f"Definition ({letter}):", "PASS" if present else "MISSING")

print("\n4. RULE 7 FEE TABLE")
fee_records = [
    r for r in records
    if r.get("chunk_type") == "consumer_commission_fee_table"
]

for record in fee_records:
    print(
        record["chunk_id"],
        "|",
        record.get("fee_category"),
        "|",
        record["token_count"],
        "tokens"
    )

print("Fee table chunks:", len(fee_records))

print("\n5. SCHEDULE I")
schedule = [
    r for r in records
    if r.get("schedule") == "Schedule I"
]

for record in schedule:
    print(
        record["chunk_id"],
        "| Section",
        record.get("schedule_section"),
        "|",
        record["token_count"],
        "tokens"
    )

print("Schedule sections:", len(schedule))

print("\n6. SOURCE METADATA")
print("Source documents:", len(set(
    r["source_document"] for r in records
)))
print("Source versions:", set(
    r["source_version"] for r in records
))
print("Notification numbers:", set(
    r["notification_number"] for r in records
))

print("\n7. FINAL RESULT")
passed = (
    len(records) == 63
    and len(ids) == len(set(ids))
    and all(r["text"].strip() for r in records)
    and all(r["token_count"] <= 240 for r in records)
    and all(rule_counts[n] > 0 for n in range(1, 19))
    and all(f"({letter})" in rule2 for letter in "abcdefghijkl")
    and len(fee_records) == 3
    and len(schedule) == 4
)

print("STRUCTURAL AUDIT:", "PASS" if passed else "REVIEW REQUIRED")
print("=" * 75)
