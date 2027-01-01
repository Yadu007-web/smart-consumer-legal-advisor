import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_2_integrated.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

section = next(
    (c for c in chunks if c["chunk_id"] == "CPA_2019_S038"),
    None
)

if section is None:
    raise ValueError("Section 38 not found.")

text = section["text"]

print("=" * 65)
print("SECTION 38 — PROCEDURE ON ADMISSION OF COMPLAINT")
print("=" * 65)

print(f"Characters: {len(text)}")
print(f"Words: {len(text.split())}")

print("\nPOTENTIAL STRUCTURAL MARKERS")
print("-" * 65)

patterns = {
    "Subsections": r"(?m)^\s*\(\d+\)",
    "Alphabetical clauses": r"(?m)^\s*\([a-z]\)",
    "Roman clauses": r"(?m)^\s*\([ivxlcdm]+\)",
    "Provisos": r"(?i)\bprovided that\b",
    "Explanations": r"(?i)\bexplanation\b",
}

for name, pattern in patterns.items():
    matches = list(re.finditer(pattern, text))
    print(f"\n{name}: {len(matches)}")

    for match in matches:
        start = max(0, match.start() - 40)
        end = min(len(text), match.end() + 100)
        print(" ", repr(text[start:end].replace("\n", " ")))

print("\n" + "=" * 65)
print("COMPLETE SECTION 38 TEXT")
print("=" * 65)
print(text)