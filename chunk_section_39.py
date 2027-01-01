import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

INPUT_FILE = CHUNKS_DIR / "all_legal_chunks_section_101_integrated.json"
OUTPUT_FILE = CHUNKS_DIR / "consumer_protection_act_section_39_chunks.json"

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    all_chunks = json.load(file)

section = next(
    c for c in all_chunks
    if c["chunk_id"] == "CPA_2019_S039"
)

text = section["text"]

# Separate section heading from subsection (1).
heading_match = re.match(
    r"^(39\.\s*Findings of District Commission\.\s*—)\s*\(1\)\s*",
    text
)

if not heading_match:
    raise ValueError("Section heading or subsection (1) not detected.")

heading = heading_match.group(1)
body = text[heading_match.end():]

# Locate subsection boundaries.
markers = list(re.finditer(r"(?m)^\((\d+)\)", body))

if [m.group(1) for m in markers] != ["2", "3", "4"]:
    raise ValueError("Unexpected subsection structure.")

subsection_1 = body[:markers[0].start()].strip()

subsections = {}

for index, marker in enumerate(markers):
    start = marker.start()
    end = (
        markers[index + 1].start()
        if index + 1 < len(markers)
        else len(body)
    )
    subsections[marker.group(1)] = body[start:end].strip()

# Extract the introductory text and top-level clauses from subsection (1).
clause_matches = list(
    re.finditer(r"(?m)^\(([a-n])\)\s*", subsection_1)
)

if [m.group(1) for m in clause_matches] != list("abcdefghijklmn"):
    raise ValueError("Unexpected clause sequence.")

intro = subsection_1[:clause_matches[0].start()].strip()

clauses = {}

for index, marker in enumerate(clause_matches):
    start = marker.start()
    end = (
        clause_matches[index + 1].start()
        if index + 1 < len(clause_matches)
        else len(subsection_1)
    )
    clauses[marker.group(1)] = subsection_1[start:end].strip()

# Build seven semantically grouped chunks.
groups = [
    ("01", heading + "(1) " + intro + "\n" +
     "\n".join(clauses[x] for x in "abc")),

    ("02", "\n".join(clauses[x] for x in "def")),

    ("03", "\n".join(clauses[x] for x in "ghij")),

    ("04", "\n".join(clauses[x] for x in "klmn")),

    ("05", subsections["2"]),

    ("06", subsections["3"]),

    ("07", subsections["4"]),
]

generated = []

for number, chunk_text in groups:
    generated.append({
        "chunk_id": f"CPA_2019_S039_C{number}",
        "chunk_type": "legal_subsection",
        "section_number": 39,
        "section_title": section["section_title"],
        "chapter": section["chapter"],
        "chapter_title": section["chapter_title"],
        "chunk_number": int(number),
        "text": chunk_text,
        "footnote_ids": section.get("footnote_ids", []),
        "source_document": section["source_document"],
        "source_version": section["source_version"],
        "source_pages": section["source_pages"],
    })

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(generated, file, indent=4, ensure_ascii=False)

print("SECTION 39 CHUNK GENERATION COMPLETE")
print("=" * 60)
print("Total chunks:", len(generated))

for chunk in generated:
    print(
        chunk["chunk_id"],
        "| Words:", len(chunk["text"].split())
    )

print("\nOutput:", OUTPUT_FILE)