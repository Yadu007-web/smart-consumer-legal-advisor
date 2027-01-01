import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_39_integrated.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

rule = next(
    c for c in chunks
    if c["chunk_id"] == "ECOM_2020_R04"
)

text = rule["text"]

# Detect sub-rule markers.
markers = list(
    re.finditer(r"(?m)^\s*\((\d+)\)", text)
)

subrules = {}

for index, marker in enumerate(markers):
    start = marker.start()
    end = (
        markers[index + 1].start()
        if index + 1 < len(markers)
        else len(text)
    )

    number = marker.group(1)
    subrules[number] = text[start:end]

print("=" * 65)
print("E-COMMERCE RULE 4 STRUCTURE ANALYSIS")
print("=" * 65)

detected = list(subrules.keys())
expected = [str(i) for i in range(1, 12)]

print("Sub-rules detected:", detected)
print("Expected:", expected)

assert detected == expected

print("\nCLAUSE ANALYSIS")
print("-" * 65)

for number, subrule_text in subrules.items():

    clauses = re.findall(
        r"(?m)^\s*\(([a-z])\)",
        subrule_text
    )

    if clauses:
        print(f"Sub-rule ({number}): {clauses}")
    else:
        print(f"Sub-rule ({number}): No alphabetic clauses")

print("\nSub-rule sequence correct:", detected == expected)

print("\nSTRUCTURE VALIDATION PASSED")