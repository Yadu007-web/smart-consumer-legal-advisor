import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_38_integrated.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

matches = [
    chunk for chunk in chunks
    if chunk["chunk_id"] == "CPA_2019_S101"
]

if len(matches) != 1:
    raise ValueError(
        f"Expected exactly one Section 101 chunk, found {len(matches)}"
    )

section = matches[0]
text = section["text"]

# Detect subsection (1) attached to the section heading.
heading_match = re.search(
    r"101\..*?—\s*\((\d+)\)",
    text,
    flags=re.DOTALL
)

subsections = []

if heading_match:
    subsections.append(heading_match.group(1))

# Detect subsequent subsection headings at the beginning of a line.
remaining_text = text[heading_match.end():] if heading_match else text

subsequent_subsections = re.findall(
    r"(?m)^\s*\((\d+)\)(?=\s)",
    remaining_text
)

subsections.extend(subsequent_subsections)

# Detect top-level alphabetic clauses.
clauses = re.findall(
    r"(?m)^\s*\(([a-z]{1,2})\)",
    text
)

expected_clauses = (
    list("abcdefghijklmnopqrstuvwxyz")
    + ["z" + letter for letter in "abcdefghij"]
)

print("SECTION 101 STRUCTURE ANALYSIS")
print("=" * 60)

print("Subsections detected:", subsections)
print("Total clauses detected:", len(clauses))
print("First clause:", clauses[0] if clauses else None)
print("Last clause:", clauses[-1] if clauses else None)

print("\nCLAUSE SEQUENCE")
print("-" * 60)

for index, clause in enumerate(clauses, start=1):
    print(f"{index:02d}. ({clause})")

print("\nVALIDATION")
print("-" * 60)

subsections_correct = subsections == ["1", "2"]
clause_count_correct = len(clauses) == 36
clause_sequence_correct = clauses == expected_clauses

print("Subsections correct:", subsections_correct)
print("Clause count correct:", clause_count_correct)
print("Clause sequence correct:", clause_sequence_correct)

if (
    subsections_correct
    and clause_count_correct
    and clause_sequence_correct
):
    print("\nSTRUCTURE VALIDATION PASSED")
else:
    print("\nSTRUCTURE VALIDATION FAILED")