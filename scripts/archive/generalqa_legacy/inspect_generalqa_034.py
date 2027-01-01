import csv
from pathlib import Path

SOURCE = Path(
    "data/research/GrahakNyay/data/GeneralQA/"
    "generalqa_corrected_draft_v12.csv"
)

if not SOURCE.exists():
    raise FileNotFoundError(f"Source file not found: {SOURCE}")

with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

matches = [
    row for row in rows
    if row.get("source_entry_id", "").strip() == "GENERAL_034"
]

if not matches:
    print("GENERAL_034 was not found.")
    print("Available IDs:")
    for row in rows:
        print(row.get("source_entry_id"))
    raise SystemExit(1)

for row in matches:
    print("=" * 80)

    for key, value in row.items():
        print(f"\n{key}:\n{value}")

print("\nInspection completed.")