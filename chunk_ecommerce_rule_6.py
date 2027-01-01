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
    / "consumer_protection_ecommerce_rule_6_chunks.json"
)

# --------------------------------------------------
# LOAD RULE 6
# --------------------------------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    rules = json.load(file)

rule = next(
    (r for r in rules if r["rule_number"] == 6),
    None
)

if rule is None:
    raise ValueError("Rule 6 not found.")

original_text = rule["full_text"]

# --------------------------------------------------
# EXTRACT RULE HEADING
# --------------------------------------------------

heading_match = re.match(
    r"^\s*(6\.\s*Duties of sellers on marketplace\.)",
    original_text
)

if not heading_match:
    raise ValueError("Original Rule 6 heading not found.")

heading = heading_match.group(1)

# --------------------------------------------------
# EXTRACT SUB-RULES
# --------------------------------------------------

subrule_pattern = re.compile(
    r"(?m)(?:[–—][ \t]*|^[ \t]*)\((\d+)\)[ \t]*"
)

matches = list(subrule_pattern.finditer(original_text))

if len(matches) != 5:
    raise ValueError(
        f"Expected 5 sub-rules, found {len(matches)}."
    )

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
# EXTRACT CLAUSES
# --------------------------------------------------

def extract_clauses(subrule_text, expected_count):

    pattern = re.compile(
        r"(?m)^[ \t]*\(([a-z])\)[ \t]*"
    )

    matches = list(pattern.finditer(subrule_text))

    if len(matches) != expected_count:
        raise ValueError(
            f"Expected {expected_count} clauses, found {len(matches)}."
        )

    clauses = {}

    for index, match in enumerate(matches):

        letter = match.group(1)
        start = match.start()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(subrule_text)
        )

        clauses[letter] = subrule_text[start:end].strip()

    return clauses


clauses_4 = extract_clauses(subrules[4], 4)
clauses_5 = extract_clauses(subrules[5], 9)

# --------------------------------------------------
# VALIDATE PROVISO
# --------------------------------------------------

if "Provided that" not in subrules[3]:
    raise ValueError("Force majeure proviso missing.")

# --------------------------------------------------
# BUILD CHUNKS
# --------------------------------------------------

chunk_definitions = [
    (
        "C01",
        "Rule heading and sub-rule (1): Unfair trade practices",
        heading + "\n" + subrules[1]
    ),
    (
        "C02",
        "Sub-rule (2): False consumer representation and misleading reviews",
        subrules[2]
    ),
    (
        "C03",
        "Sub-rule (3): Returns, refunds and force majeure exception",
        subrules[3]
    ),
    (
        "C04",
        "Sub-rule (4), clauses (a)-(b): Contract and grievance officer",
        subrules[4].split("(a)", 1)[0].strip()
        + "\n"
        + clauses_4["a"]
        + "\n"
        + clauses_4["b"]
    ),
    (
        "C05",
        "Sub-rule (4), clauses (c)-(d): Advertising and seller details",
        clauses_4["c"]
        + "\n"
        + clauses_4["d"]
    ),
    (
        "C06",
        "Sub-rule (5), clauses (a)-(c): Contractual information, pricing and notices",
        subrules[5].split("(a)", 1)[0].strip()
        + "\n"
        + clauses_5["a"]
        + "\n"
        + clauses_5["b"]
        + "\n"
        + clauses_5["c"]
    ),
    (
        "C07",
        "Sub-rule (5), clauses (d)-(f): Product information, grievance officer and importer",
        clauses_5["d"]
        + "\n"
        + clauses_5["e"]
        + "\n"
        + clauses_5["f"]
    ),
    (
        "C08",
        "Sub-rule (5), clauses (g)-(i): Returns, delivery and warranties",
        clauses_5["g"]
        + "\n"
        + clauses_5["h"]
        + "\n"
        + clauses_5["i"]
    )
]

# --------------------------------------------------
# CREATE CHUNKS
# --------------------------------------------------

chunks = []

for suffix, description, chunk_text in chunk_definitions:

    chunks.append({
        "chunk_id": f"ECOM_2020_R06_{suffix}",
        "chunk_type": "ecommerce_rule_subsection",
        "rule_number": 6,
        "rule_title": rule["rule_title"],
        "chunk_description": description,
        "text": chunk_text.strip(),
        "source_document": rule["source_document"],
        "source_version": rule["source_version"],
        "notification_date": rule.get("notification_date"),
        "notification_number": rule.get("notification_number"),
        "source_pages": rule["source_pages"]
    })

# --------------------------------------------------
# VALIDATE BASIC STRUCTURE
# --------------------------------------------------

if len(chunks) != 8:
    raise ValueError("Expected exactly 8 chunks.")

if len({c["chunk_id"] for c in chunks}) != 8:
    raise ValueError("Duplicate chunk IDs detected.")

if not all(c["text"].strip() for c in chunks):
    raise ValueError("Empty chunk detected.")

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

print("E-COMMERCE RULE 6 CHUNKING COMPLETE")
print("=" * 65)

print(f"Original words: {len(original_text.split())}")
print(f"Total chunks: {len(chunks)}")

for chunk in chunks:
    print(
        f"{chunk['chunk_id']} | "
        f"{len(chunk['text'].split())} words | "
        f"{chunk['chunk_description']}"
    )

print("\nUnique IDs:", len({c["chunk_id"] for c in chunks}))
print("Rule heading preserved:", heading in chunks[0]["text"])
print(f"Output: {OUTPUT_FILE}")