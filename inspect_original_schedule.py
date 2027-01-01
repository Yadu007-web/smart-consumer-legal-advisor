from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent

FILE = (
    ROOT / "data" / "processed" / "legal_documents"
    / "consumer_commission_rules_2020_raw.txt"
)

text = FILE.read_text(encoding="utf-8")

match = re.search(r"(?i)SCHEDULE\s*[-–]?\s*I", text)

if not match:
    raise ValueError("Schedule I not found.")

schedule = text[match.start():]

print("=" * 85)
print("ORIGINAL SCHEDULE I — EXTRACTED SOURCE")
print("=" * 85)

for number, line in enumerate(schedule.splitlines(), start=1):
    print(f"{number:03d}: {line}")

print("\n" + "=" * 85)
print("ORIGINAL SCHEDULE INSPECTION COMPLETE")
print("=" * 85)
