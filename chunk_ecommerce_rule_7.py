import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_ecommerce_rule_7_chunks.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

rule = next(
    (r for r in rules if r["rule_number"] == 7),
    None
)

if rule is None:
    raise ValueError("Rule 7 not found.")

original_text = rule["full_text"]

# --------------------------------------------------
# EXTRACT RULE HEADING AND SUB-RULES
# --------------------------------------------------

subrule_pattern = re.compile(
    r"(?m)^[ \t]*\((\d+)\)[ \t]*"
)

matches = list(subrule_pattern.finditer(original_text))

if len(matches) != 5:
    raise ValueError("Expected exactly 5 sub-rules.")

heading = original_text[:matches[0].start()].strip()

subrules = {}

for index, match in enumerate(matches):
    number = int(match.group(1))

    start = match.start()
    end = (
        matches[index + 1].start()
        if index + 1 < len(matches)
        else len(original_text)
    )

    subrules[number] = original_text[start:end].strip()

# --------------------------------------------------
# EXTRACT CLAUSES FROM SUB-RULE (1)
# --------------------------------------------------

subrule_1 = subrules[1]

clause_pattern = re.compile(
    r"(?m)^[ \t]*\(([a-f])\)[ \t]*"
)

clause_matches = list(clause_pattern.finditer(subrule_1))

if [m.group(1) for m in clause_matches] != list("abcdef"):
    raise ValueError("Expected clauses (a) to (f).")

intro = subrule_1[:clause_matches[0].start()].strip()

clauses = {}

for index, match in enumerate(clause_matches):
    letter = match.group(1)

    start = match.start()
    end = (
        clause_matches[index + 1].start()
        if index + 1 < len(clause_matches)
        else len(subrule_1)
    )

    clauses[letter] = subrule_1[start:end].strip()

# --------------------------------------------------
# DEFINE SEMANTIC CHUNKS
# --------------------------------------------------

chunk_definitions = [
    {
        "suffix": "C01",
        "text": intro + "\n" + clauses["a"],
    },
    {
        "suffix": "C02",
        "text": clauses["b"] + "\n" + clauses["c"],
    },
    {
        "suffix": "C03",
        "text": clauses["d"] + "\n" + clauses["e"] + "\n" + clauses["f"],
    },
    {
        "suffix": "C04",
        "text": subrules[2],
    },
    {
        "suffix": "C05",
        "text": subrules[3],
    },
    {
        "suffix": "C06",
        "text": subrules[4],
    },
    {
        "suffix": "C07",
        "text": subrules[5],
    },
]

# Attach original heading to first chunk
chunk_definitions[0]["text"] = (
    heading + "\n" + chunk_definitions[0]["text"]
)

# --------------------------------------------------
# BUILD CHUNK RECORDS
# --------------------------------------------------

chunks = []

for definition in chunk_definitions:
    chunk_id = (
        f"{rule['rule_id']}_{definition['suffix']}"
    )

    chunks.append({
        "chunk_id": chunk_id,
        "chunk_type": "legal_rule",
        "rule_number": 7,
        "rule_title": rule["rule_title"],
        "text": definition["text"].strip(),
        "source_document": rule["source_document"],
        "source_version": rule["source_version"],
        "notification_date": rule["notification_date"],
        "notification_number": rule["notification_number"],
        "source_pages": rule["source_pages"],
    })

# --------------------------------------------------
# SAVE
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        chunks,
        file,
        indent=4,
        ensure_ascii=False
    )

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("E-COMMERCE RULE 7 CHUNKING COMPLETE")
print("=" * 60)

print(f"Original words: {len(original_text.split())}")
print(f"Total chunks: {len(chunks)}")

for chunk in chunks:
    print(
        f"{chunk['chunk_id']} | "
        f"{len(chunk['text'].split())} words"
    )

print(f"\nOutput: {OUTPUT_FILE}")