import csv
from pathlib import Path

BASE = Path("data/research/GrahakNyay/data/GeneralQA")

OLD_FILE = BASE / "generalqa_corrected_draft_v12.csv"
NEW_FILE = BASE / "generalqa_final_reviewed.csv"

def load_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

old_rows = load_csv(OLD_FILE)
new_rows = load_csv(NEW_FILE)

old = {r["source_entry_id"]: r for r in old_rows}
new = {r["source_entry_id"]: r for r in new_rows}

print("=" * 70)
print("GENERALQA SECTOR RESTRUCTURING AUDIT")
print("=" * 70)

checks = {}

checks["Record count"] = len(new_rows) == 56
checks["Unique IDs"] = len(new) == len(new_rows)
checks["Original IDs preserved"] = set(old).issubset(set(new))

new_ids = {"GENERAL_054", "GENERAL_055", "GENERAL_056"}
checks["Three new IDs present"] = new_ids.issubset(set(new))

checks["No unexpected IDs"] = (
    set(new) == set(old) | new_ids
)

checks["Only GENERAL_034 changed among original records"] = all(
    old[key] == new[key]
    for key in old
    if key != "GENERAL_034"
)

overview = new["GENERAL_034"]

checks["GENERAL_034 updated"] = (
    "sector-specific grievance mechanisms" in
    overview["proposed_corrected_answer"]
    and "Consumer Commission" in
    overview["proposed_corrected_answer"]
    and "GENERAL_054" in overview["relevant_provisions_or_sources"]
    and "GENERAL_055" in overview["relevant_provisions_or_sources"]
    and "GENERAL_056" in overview["relevant_provisions_or_sources"]
)

for source_id in sorted(new_ids):
    row = new[source_id]

    checks[f"{source_id} question present"] = bool(row["Question"].strip())
    checks[f"{source_id} answer present"] = bool(
        row["proposed_corrected_answer"].strip()
    )
    checks[f"{source_id} source URLs present"] = bool(
        row["primary_source_urls"].strip()
    )
    checks[f"{source_id} review status present"] = bool(
        row["review_status"].strip()
    )

checks["All records have questions"] = all(
    r["Question"].strip() for r in new_rows
)

checks["All records have proposed answers"] = all(
    r["proposed_corrected_answer"].strip() for r in new_rows
)

for name, passed in checks.items():
    print(f"[{'PASS' if passed else 'FAIL'}] {name}")

print("-" * 70)
print(f"Passed: {sum(checks.values())}/{len(checks)}")
print(f"Failed: {len(checks) - sum(checks.values())}")

if not all(checks.values()):
    raise SystemExit("\nAUDIT FAILED. Do not rebuild chunks.")

print("\nAUDIT PASSED.")
print("Updated CSV is structurally consistent.")