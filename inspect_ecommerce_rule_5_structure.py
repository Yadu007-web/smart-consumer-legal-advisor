import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

rule = next(
    item for item in rules
    if item["rule_number"] == 5
)

text = rule["full_text"]

print("=" * 70)
print("E-COMMERCE RULE 5 STRUCTURE ANALYSIS")
print("=" * 70)

# Detect sub-rules, including (1) after the heading's em dash.
subrule_pattern = re.compile(
    r"(?m)(?:[–—][ \t]*|^[ \t]*)\((\d+)\)[ \t]*"
)

subrules = list(subrule_pattern.finditer(text))

print("\nMAIN SUB-RULES")
print("-" * 70)

for i, match in enumerate(subrules):
    end = (
        subrules[i + 1].start()
        if i + 1 < len(subrules)
        else len(text)
    )

    content = text[match.start():end]

    print(
        f"Sub-rule ({match.group(1)}) | "
        f"{len(content.split())} words"
    )

# Locate sub-rule (3) by its actual number.
subrule_3_index = next(
    i for i, match in enumerate(subrules)
    if match.group(1) == "3"
)

start = subrules[subrule_3_index].start()
end = (
    subrules[subrule_3_index + 1].start()
    if subrule_3_index + 1 < len(subrules)
    else len(text)
)

section_three = text[start:end]

# Detect clauses (a) to (f).
clause_pattern = re.compile(
    r"(?m)^[ \t]*\(([a-f])\)[ \t]*"
)

clauses = list(clause_pattern.finditer(section_three))

print("\nCLAUSES IN SUB-RULE (3)")
print("-" * 70)

for i, match in enumerate(clauses):
    clause_end = (
        clauses[i + 1].start()
        if i + 1 < len(clauses)
        else len(section_three)
    )

    clause_text = section_three[match.start():clause_end]

    print(
        f"Clause ({match.group(1)}) | "
        f"{len(clause_text.split())} words"
    )

detected_subrules = [
    int(match.group(1)) for match in subrules
]

detected_clauses = [
    match.group(1) for match in clauses
]

# Check that the proviso remains within clause (a).
clause_a = None

if clauses:
    clause_a = section_three[
        clauses[0].start():
        clauses[1].start()
    ]

checks = {
    "Five main sub-rules detected":
        detected_subrules == [1, 2, 3, 4, 5],

    "Six clauses detected":
        detected_clauses == list("abcdef"),

    "Proviso attached to clause (a)":
        clause_a is not None
        and "Provided that" in clause_a,
}

print("\nSTRUCTURE VALIDATION")
print("-" * 70)

for name, passed in checks.items():
    print(f"{name}: {passed}")

if not all(checks.values()):
    raise AssertionError("Structure validation failed.")

print("\nSTRUCTURE VALIDATION PASSED")