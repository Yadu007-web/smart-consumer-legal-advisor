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
    / "consumer_protection_ecommerce_rule_5_chunks.json"
)

# --------------------------------------------------
# LOAD SOURCE
# --------------------------------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

rule = next(
    item for item in rules
    if item["rule_number"] == 5
)

text = rule["full_text"]

# --------------------------------------------------
# DETECT MAIN SUB-RULES
# --------------------------------------------------

pattern = re.compile(
    r"(?m)(?:[–—][ \t]*|^[ \t]*)\((\d+)\)[ \t]*"
)

matches = list(pattern.finditer(text))

detected = [int(m.group(1)) for m in matches]

if detected != [1, 2, 3, 4, 5]:
    raise ValueError(
        f"Unexpected sub-rule structure: {detected}"
    )

# --------------------------------------------------
# EXTRACT SUB-RULES
# --------------------------------------------------

subrules = {}

for i, match in enumerate(matches):

    end = (
        matches[i + 1].start()
        if i + 1 < len(matches)
        else len(text)
    )

    # Include the heading and opening text in sub-rule 1.
    start = 0 if match.group(1) == "1" else match.start()

    subrules[int(match.group(1))] = text[start:end]

# --------------------------------------------------
# EXTRACT CLAUSES FROM SUB-RULE (3)
# --------------------------------------------------

section_three = subrules[3]

clause_pattern = re.compile(
    r"(?m)^[ \t]*\(([a-f])\)[ \t]*"
)

clause_matches = list(
    clause_pattern.finditer(section_three)
)

detected_clauses = [
    match.group(1) for match in clause_matches
]

if detected_clauses != list("abcdef"):
    raise ValueError(
        f"Unexpected clause structure: {detected_clauses}"
    )

clauses = {}

for i, match in enumerate(clause_matches):

    end = (
        clause_matches[i + 1].start()
        if i + 1 < len(clause_matches)
        else len(section_three)
    )

    clauses[match.group(1)] = section_three[
        match.start():end
    ]

# Introduction before clause (a).
intro = section_three[:clause_matches[0].start()]

# Ensure clause (a) retains its proviso.
if "Provided that" not in clauses["a"]:
    raise ValueError(
        "Clause (a) proviso is missing."
    )

# --------------------------------------------------
# CREATE SEMANTIC CHUNK GROUPS
# --------------------------------------------------

groups = [
    (
        subrules[1],
        "Sub-rule (1)"
    ),
    (
        subrules[2],
        "Sub-rule (2)"
    ),
    (
        intro + clauses["a"],
        "Sub-rule (3), introduction and clause (a)"
    ),
    (
        clauses["b"] + clauses["c"] + clauses["d"],
        "Sub-rule (3), clauses (b)-(d)"
    ),
    (
        clauses["e"] + clauses["f"],
        "Sub-rule (3), clauses (e)-(f)"
    ),
    (
        subrules[4],
        "Sub-rule (4)"
    ),
    (
        subrules[5],
        "Sub-rule (5)"
    )
]

# --------------------------------------------------
# GENERATE CHUNKS
# --------------------------------------------------

chunks = []

for index, (chunk_text, description) in enumerate(
    groups, start=1
):

    chunk = {
        "chunk_id": f"ECOM_2020_R05_C{index:02d}",
        "chunk_type": "ecommerce_rule_subsection",
        "rule_number": 5,
        "rule_title": rule["rule_title"],
        "chunk_description": description,
        "text": chunk_text,
        "source_document": rule["source_document"],
        "source_version": rule["source_version"],
        "notification_date": rule["notification_date"],
        "notification_number": rule["notification_number"],
        "source_pages": rule["source_pages"]
    }

    chunks.append(chunk)

# --------------------------------------------------
# SAVE OUTPUT
# --------------------------------------------------

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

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

print("E-COMMERCE RULE 5 CHUNK GENERATION COMPLETE")
print("=" * 65)

print(f"Total chunks: {len(chunks)}")

for chunk in chunks:
    print(
        f"{chunk['chunk_id']} | "
        f"{len(chunk['text'].split())} words | "
        f"{chunk['chunk_description']}"
    )

print(f"\nOutput: {OUTPUT_FILE}")