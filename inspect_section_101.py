import json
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
        f"Expected one Section 101 chunk, found {len(matches)}"
    )

section = matches[0]

print("=" * 70)
print("SECTION 101 — ORIGINAL LEGAL TEXT")
print("=" * 70)

print("Title:", section["section_title"])
print("Characters:", len(section["text"]))
print("Words:", len(section["text"].split()))

print("\nFULL TEXT")
print("-" * 70)
print(section["text"])