import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

INPUT_FILE = CHUNKS_DIR / "all_legal_chunks_section_39_integrated.json"

OUTPUT_FILE = (
    CHUNKS_DIR / "consumer_protection_ecommerce_rule_4_chunks.json"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    all_chunks = json.load(file)

rule = next(
    c for c in all_chunks
    if c["chunk_id"] == "ECOM_2020_R04"
)

text = rule["text"]

markers = list(
    re.finditer(r"(?m)^\s*\((\d+)\)", text)
)

if [m.group(1) for m in markers] != [str(i) for i in range(1, 12)]:
    raise ValueError("Unexpected sub-rule sequence.")

# Seven groups of complete sub-rules.
groups = [
    (0, 0),    # Sub-rule 1
    (1, 1),    # Sub-rule 2
    (2, 2),    # Sub-rule 3
    (3, 3),    # Sub-rule 4
    (4, 4),    # Sub-rule 5
    (5, 6),    # Sub-rules 6-7
    (7, 9),    # Sub-rules 8-10
    (10, 10),  # Sub-rule 11
]

generated = []

for chunk_number, (first, last) in enumerate(groups, start=1):

    start = (
        0 if first == 0
        else markers[first].start()
    )

    end = (
        markers[last + 1].start()
        if last + 1 < len(markers)
        else len(text)
    )

    chunk_text = text[start:end].strip()

    generated.append({
        "chunk_id": f"ECOM_2020_R04_C{chunk_number:02d}",
        "chunk_type": "ecommerce_rule",
        "rule_number": 4,
        "rule_title": rule["rule_title"],
        "chunk_number": chunk_number,
        "text": chunk_text,
        "source_document": rule["source_document"],
        "source_version": rule["source_version"],
        "notification_date": rule["notification_date"],
        "notification_number": rule["notification_number"],
        "source_pages": rule["source_pages"],
    })

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(generated, file, indent=4, ensure_ascii=False)

print("E-COMMERCE RULE 4 CHUNK GENERATION COMPLETE")
print("=" * 65)

print("Total chunks:", len(generated))

for chunk in generated:
    print(
        chunk["chunk_id"],
        "| Words:", len(chunk["text"].split())
    )

print("\nOutput:", OUTPUT_FILE)