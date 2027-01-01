import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_101_integrated.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

section = next(
    c for c in chunks
    if c["chunk_id"] == "CPA_2019_S039"
)

text = section["text"]

# Detect subsection markers at the beginning of lines.
subsections = re.findall(
    r"(?:—|\n)\s*\((\d+)\)",
    text
)

# Detect top-level alphabetic clauses.
clauses = re.findall(
    r"(?m)^\(([a-z])\)",
    text
)

expected_subsections = ["1", "2", "3", "4"]
expected_clauses = list("abcdefghijklmn")

print("=" * 65)
print("SECTION 39 STRUCTURE ANALYSIS")
print("=" * 65)

print("Subsections detected:", subsections)
print("Expected subsections:", expected_subsections)

print("\nClauses detected:", clauses)
print("Expected clauses:", expected_clauses)

print("\nSubsection sequence correct:", subsections == expected_subsections)
print("Clause sequence correct:", clauses == expected_clauses)

assert subsections == expected_subsections
assert clauses == expected_clauses

print("\nSTRUCTURE VALIDATION PASSED")