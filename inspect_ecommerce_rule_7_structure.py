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
    (r for r in rules if r["rule_number"] == 7),
    None
)

if rule is None:
    raise ValueError("Rule 7 not found.")

text = rule["full_text"]

print("=" * 75)
print("RULE 7 STRUCTURAL ANALYSIS")
print("=" * 75)

# Find sub-rule boundaries
subrule_pattern = re.compile(
    r"(?m)^[ \t]*\((\d+)\)[ \t]*"
)

subrules = list(subrule_pattern.finditer(text))

print(f"\nTotal sub-rules detected: {len(subrules)}")

for index, match in enumerate(subrules):

    start = match.start()
    end = (
        subrules[index + 1].start()
        if index + 1 < len(subrules)
        else len(text)
    )

    subrule_text = text[start:end]

    subrule_number = match.group(1)

    print("\n" + "-" * 75)
    print(f"SUB-RULE ({subrule_number})")
    print("-" * 75)

    print(f"Words: {len(subrule_text.split())}")

    # Detect alphabetic clauses
    clause_pattern = re.compile(
        r"(?m)^[ \t]*\(([a-z])\)[ \t]*"
    )

    clauses = clause_pattern.findall(subrule_text)

    print(f"Clauses detected: {clauses}")
    print(f"Clause count: {len(clauses)}")

    # Check for provisos
    provisos = re.findall(
        r"\bProvided that\b",
        subrule_text,
        flags=re.IGNORECASE
    )

    print(f"Provisos detected: {len(provisos)}")

    if provisos:
        print("Proviso text:")
        for proviso in provisos:
            position = subrule_text.lower().find(
                proviso.lower()
            )
            print(subrule_text[position:].strip())

    print("\nSub-rule text:")
    print(subrule_text.strip())

# Check heading
heading = "7. Duties and liabilities of inventory e-commerce entities"

print("\n" + "=" * 75)
print("STRUCTURAL VALIDATION")
print("=" * 75)

checks = {
    "Rule 7 heading present": heading in text,
    "Exactly 5 sub-rules detected": len(subrules) == 5,
    "Sub-rule numbering correct": [
        match.group(1) for match in subrules
    ] == ["1", "2", "3", "4", "5"],
    "All six clauses in sub-rule (1) detected": (
        len(subrules) > 0
        and re.findall(
            r"(?m)^[ \t]*\(([a-f])\)[ \t]*",
            text[subrules[0].start():subrules[1].start()]
        ) == list("abcdef")
    ),
    "Force majeure proviso preserved": (
        "force majeure" in text.lower()
    ),
}

for name, result in checks.items():
    print(f"{name}: {result}")

print("\nVALIDATION RESULT")

if all(checks.values()):
    print("RULE 7 STRUCTURE VALIDATION PASSED")
else:
    print("RULE 7 STRUCTURE VALIDATION FAILED")
    raise AssertionError("Structural validation failed.")