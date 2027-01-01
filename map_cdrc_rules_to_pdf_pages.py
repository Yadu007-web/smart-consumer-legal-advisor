import re
from pathlib import Path
from collections import defaultdict

file = Path(
    "data/processed/legal_documents/"
    "consumer_commission_rules_2020_raw.txt"
)

raw = file.read_text(encoding="utf-8")

current_page = None
current_rule = None
rule_pages = defaultdict(set)
schedule_pages = defaultdict(set)
in_schedule = False
current_schedule_section = None

for line in raw.splitlines():

    page_match = re.search(r"PDF PAGE\s+(\d+)", line)

    if page_match:
        current_page = int(page_match.group(1))

    if current_page is None:
        continue

    if re.search(r"Schedule-I|\bSCHEDULE-I\b", line, re.I):
        in_schedule = True
        current_rule = None

    if in_schedule:
        section_match = re.match(
            r"\s*([1-4])\.?\s+",
            line
        )

        if section_match:
            current_schedule_section = int(section_match.group(1))

        if current_schedule_section:
            schedule_pages[current_schedule_section].add(
                current_page
            )

        continue

    rule_match = re.match(
        r"\s*(\d{1,2})\.\s+[A-Z][A-Za-z]",
        line
    )

    if rule_match:
        number = int(rule_match.group(1))

        if 1 <= number <= 18:
            current_rule = number

    if current_rule:
        rule_pages[current_rule].add(current_page)

print("=" * 70)
print("CDRC RULE-TO-PDF-PAGE MAPPING")
print("=" * 70)

for number in range(1, 19):
    pages = sorted(rule_pages[number])
    print(f"Rule {number:02d}: {pages}")

print("\nSCHEDULE I")
for section in range(1, 5):
    print(f"Section {section}: {sorted(schedule_pages[section])}")

print("\nMAPPING COMPLETE")
