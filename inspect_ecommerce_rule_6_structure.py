import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data"
    / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

rule = next(
    (r for r in rules if r["rule_number"] == 6),
    None
)

if rule is None:
    raise ValueError("Rule 6 not found.")

text = rule["full_text"]

# --------------------------------------------------
# DETECT SUB-RULES
# --------------------------------------------------

pattern = re.compile(
    r"(?m)(?:[–—][ \t]*|^[ \t]*)\((\d+)\)[ \t]*"
)

matches = list(pattern.finditer(text))

print("=" * 70)
print("RULE 6 STRUCTURAL ANALYSIS")
print("=" * 70)

print(f"\nTotal sub-rules detected: {len(matches)}")

subrules = {}

for index, match in enumerate(matches):

    number = int(match.group(1))
    start = match.start()

    end = (
        matches[index + 1].start()
        if index + 1 < len(matches)
        else len(text)
    )

    subrule_text = text[start:end].strip()

    subrules[number] = subrule_text

    print(
        f"\nSub-rule ({number}) | "
        f"{len(subrule_text.split())} words"
    )

    print(subrule_text[:250].replace("\n", " "))

# --------------------------------------------------
# DETECT LETTERED CLAUSES
# --------------------------------------------------

print("\n" + "=" * 70)
print("LETTERED CLAUSE ANALYSIS")
print("=" * 70)

for number in [4, 5]:

    if number not in subrules:
        print(f"\nSub-rule ({number}) not found.")
        continue

    subrule_text = subrules[number]

    clause_pattern = re.compile(
        r"(?m)^[ \t]*\(([a-z])\)[ \t]*"
    )

    clauses = list(clause_pattern.finditer(subrule_text))

    print(f"\nSub-rule ({number})")

    print(f"Clauses detected: {len(clauses)}")

    for index, match in enumerate(clauses):

        start = match.start()

        end = (
            clauses[index + 1].start()
            if index + 1 < len(clauses)
            else len(subrule_text)
        )

        clause_text = subrule_text[start:end].strip()

        print(
            f"  Clause ({match.group(1)}) | "
            f"{len(clause_text.split())} words"
        )

# --------------------------------------------------
# DETECT PROVISOS
# --------------------------------------------------

print("\n" + "=" * 70)
print("PROVISO ANALYSIS")
print("=" * 70)

for number, subrule_text in subrules.items():

    provisos = re.findall(
        r"\bProvided that\b",
        subrule_text,
        flags=re.IGNORECASE
    )

    if provisos:
        print(
            f"Sub-rule ({number}): "
            f"{len(provisos)} proviso(s) detected"
        )

        for match in re.finditer(
            r"\bProvided that\b",
            subrule_text,
            flags=re.IGNORECASE
        ):
            print(
                "  Context:",
                subrule_text[
                    max(0, match.start() - 80):
                    min(len(subrule_text), match.end() + 200)
                ].replace("\n", " ")
            )

# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 70)
print("STRUCTURE SUMMARY")
print("=" * 70)

print(f"Sub-rules: {len(subrules)}")
print(
    "Sub-rule numbers:",
    sorted(subrules.keys())
)

print(
    "Sub-rule (3) contains proviso:",
    "Provided that" in subrules.get(3, "")
)

print(
    "Sub-rule (4) contains clauses:",
    len(re.findall(
        r"(?m)^[ \t]*\([a-z]\)[ \t]*",
        subrules.get(4, "")
    ))
)

print(
    "Sub-rule (5) contains clauses:",
    len(re.findall(
        r"(?m)^[ \t]*\([a-z]\)[ \t]*",
        subrules.get(5, "")
    ))
)

print("\nSTRUCTURAL INSPECTION COMPLETE")