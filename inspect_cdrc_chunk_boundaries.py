import re
from pathlib import Path

file = Path(
    "data/processed/legal_documents/"
    "consumer_commission_rules_2020_raw.txt"
)

text = file.read_text(encoding="utf-8")

print("=" * 75)
print("CDRC RULE BOUNDARY INSPECTION")
print("=" * 75)

pattern = re.compile(
    r"(?m)^\s*(\d{1,2})\.\s+([^\n]+)"
)

matches = list(pattern.finditer(text))

for i, match in enumerate(matches):
    number = int(match.group(1))
    title = match.group(2).strip()

    if number < 1 or number > 18:
        continue

    start = match.start()
    end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

    section_text = text[start:end].strip()

    print(f"\nRULE {number}: {title}")
    print("Characters:", len(section_text))
    print("Beginning:", section_text[:250].replace("\n", " "))
    print("Ending:", section_text[-180:].replace("\n", " "))

print("\n" + "=" * 75)
print("SCHEDULE I FOUND:", "SCHEDULE I" in text.upper())
print("TOTAL EXTRACTED CHARACTERS:", len(text))
print("BOUNDARY INSPECTION COMPLETE")
