import json
from pathlib import Path

base = Path("data/knowledge_base/chunks")

current_file = base / "cdrc_rules_2020_chunks_refined.json"
backup_file = base / "cdrc_rules_2020_chunks_pre_page_metadata_backup.json"

current = json.loads(current_file.read_text(encoding="utf-8"))
backup = json.loads(backup_file.read_text(encoding="utf-8"))

old = {r["chunk_id"]: r for r in backup}
new = {r["chunk_id"]: r for r in current}

print("=" * 70)
print("FINAL CDRC RULES 2020 VALIDATION")
print("=" * 70)

checks = {}

checks["56 chunks"] = len(current) == 56
checks["Unique IDs"] = len(new) == 56
checks["Same IDs as backup"] = set(old) == set(new)

text_changes = [
    cid for cid in old.keys() & new.keys()
    if old[cid]["text"] != new[cid]["text"]
]

token_changes = [
    cid for cid in old.keys() & new.keys()
    if old[cid]["token_count"] != new[cid]["token_count"]
]

checks["Legal text unchanged during metadata update"] = not text_changes
checks["Token counts unchanged during metadata update"] = not token_changes
checks["No empty chunks"] = all(r["text"].strip() for r in current)
checks["Token limit <= 240"] = all(r["token_count"] <= 240 for r in current)

valid_pages = all(
    isinstance(r.get("source_pages"), dict)
    and isinstance(r["source_pages"].get("start_page"), int)
    and isinstance(r["source_pages"].get("end_page"), int)
    and r["source_pages"]["start_page"] <= r["source_pages"]["end_page"]
    for r in current
)

checks["Valid page metadata"] = valid_pages

rule_numbers = {
    r.get("rule_number")
    for r in current
    if isinstance(r.get("rule_number"), int)
}

checks["All 18 rules represented"] = rule_numbers == set(range(1, 19))

schedule_ids = {
    r["chunk_id"] for r in current
    if r["chunk_id"].startswith("CDRC_2020_SCHEDULE_I_S")
}

checks["Four Schedule I sections"] = len(schedule_ids) == 4

print("\nVALIDATION RESULTS")

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

print("\nText changes:", text_changes)
print("Token-count changes:", token_changes)
print("Largest chunk:", max(r["token_count"] for r in current))
print("Total chunks:", len(current))

print("\n" + "=" * 70)

if all(checks.values()):
    print("FINAL VALIDATION: PASS")
    print("CDRC RULES 2020 COLLECTION READY FOR AMENDMENT PROCESSING")
else:
    print("FINAL VALIDATION: REVIEW REQUIRED")

print("=" * 70)
