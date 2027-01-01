import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_39_integrated.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

matches = [
    c for c in chunks
    if c["chunk_id"] == "ECOM_2020_R04"
]

if len(matches) != 1:
    raise ValueError(f"Expected one Rule 4 chunk, found {len(matches)}")

rule = matches[0]

print("=" * 70)
print("E-COMMERCE RULE 4 — ORIGINAL LEGAL TEXT")
print("=" * 70)

print("Title:", rule["rule_title"])
print("Characters:", len(rule["text"]))
print("Words:", len(rule["text"].split()))

print("\nFULL TEXT")
print("-" * 70)
print(rule["text"])