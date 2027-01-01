import re
from pathlib import Path

file = Path(
    "data/processed/legal_documents/"
    "consumer_commission_rules_2020_raw.txt"
)

lines = file.read_text(encoding="utf-8").splitlines()

targets = {2, 7, 9, 10, 11, 12, 14}

rule_heading = re.compile(
    r"^\s*(\d{1,2})\.\s+"
)

subrule_marker = re.compile(
    r"^[ \t]*\((\d{1,2})\)[ \t]*"
)

print("=" * 85)
print("ACTUAL SUB-RULE MARKER INSPECTION")
print("=" * 85)

current_rule = None

for line_number, line in enumerate(lines, start=1):

    heading = rule_heading.match(line)

    if heading:
        number = int(heading.group(1))

        if 1 <= number <= 18:
            current_rule = number

            if current_rule in targets:
                print(
                    f"\n{'=' * 70}\n"
                    f"RULE {current_rule} | LINE {line_number}\n"
                    f"{'=' * 70}"
                )

    if current_rule not in targets:
        continue

    marker = subrule_marker.match(line)

    if marker:
        print(
            f"SUB-RULE CANDIDATE "
            f"({marker.group(1)}) | LINE {line_number}"
        )
        print("TEXT:", line.strip()[:350])

    if current_rule == 7 and re.search(
        r"Table|District Commission|State Commission|National Commission",
        line,
        re.IGNORECASE
    ):
        print("TABLE/COMMISSION:", line.strip()[:350])

print("\n" + "=" * 85)
print("ACTUAL MARKER INSPECTION COMPLETE")
