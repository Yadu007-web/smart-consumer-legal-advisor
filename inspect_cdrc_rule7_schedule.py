from pathlib import Path

path = Path(
    "data/processed/legal_documents/"
    "consumer_commission_rules_2020_raw.txt"
)

text = path.read_text(encoding="utf-8")

# Extract Rule 7 up to Rule 8.
start = text.find("7.  Fee for making complaints")

if start == -1:
    start = text.find("7. Fee for making complaints")

end = text.find("8.  Manner of filing complaints", start)

print("=" * 70)
print("COMPLETE RULE 7")
print("=" * 70)

if start == -1 or end == -1:
    print("Could not identify Rule 7 boundaries.")
else:
    print(text[start:end])

# Extract Schedule I.
start = text.find("SCHEDULE-I")

print("\n" + "=" * 70)
print("COMPLETE SCHEDULE I")
print("=" * 70)

if start == -1:
    print("Schedule I not found.")
else:
    print(text[start:])

print("\nTARGETED INSPECTION COMPLETE")
