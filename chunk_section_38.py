import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_2_integrated.json"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_act_section_38_chunks.json"
)


# --------------------------------------------------
# 1. LOAD SOURCE
# --------------------------------------------------

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

source = next(
    (chunk for chunk in chunks
     if chunk["chunk_id"] == "CPA_2019_S038"),
    None
)

if source is None:
    raise ValueError("Section 38 not found in master knowledge base.")

text = source["text"]


# --------------------------------------------------
# 2. EXTRACT SUBSECTIONS
# --------------------------------------------------

# Subsection (1) appears on the same line as the heading.
first_match = re.search(r"\(1\)\s*", text)

if not first_match:
    raise ValueError("Subsection (1) not found.")

# Subsequent subsection markers must begin a new line.
remaining_text = text[first_match.end():]

remaining_matches = list(
    re.finditer(r"(?m)^\((\d+)\)\s*", remaining_text)
)

# Convert relative positions into positions in the original text.
subsection_starts = [
    (1, 0)
]

for match in remaining_matches:
    number = int(match.group(1))
    absolute_position = first_match.end() + match.start()
    subsection_starts.append((number, absolute_position))

# Check expected subsection sequence.
expected_numbers = list(range(1, 13))
actual_numbers = [number for number, _ in subsection_starts]

if actual_numbers != expected_numbers:
    raise ValueError(
        f"Unexpected subsection structure: {actual_numbers}"
    )

subsections = {}

for index, (number, start) in enumerate(subsection_starts):

    if index + 1 < len(subsection_starts):
        end = subsection_starts[index + 1][1]
    else:
        end = len(text)

    subsections[number] = text[start:end].strip()

print("SUBSECTION EXTRACTION")
print("-" * 55)

for number, subsection_text in subsections.items():
    print(
        f"Subsection {number:02d} | "
        f"{len(subsection_text.split())} words"
    )


# --------------------------------------------------
# 3. EXTRACT TOP-LEVEL ALPHABETICAL CLAUSES
# --------------------------------------------------

def extract_clauses(subsection_text, letters):
    """
    Extract top-level alphabetic clauses beginning on a new line.

    Nested Roman clauses such as (i), (ii) are preserved
    inside their parent clause.
    """

    pattern = (
        r"(?m)^\(("
        + "|".join(letters)
        + r")\)\s*"
    )

    matches = list(re.finditer(pattern, subsection_text))

    if not matches:
        raise ValueError(
            f"No expected clauses found: {letters}"
        )

    preamble = subsection_text[:matches[0].start()].strip()

    clauses = {}

    for index, match in enumerate(matches):

        start = match.start()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(subsection_text)

        letter = match.group(1)

        clauses[letter] = subsection_text[start:end].strip()

    return preamble, clauses


# --------------------------------------------------
# 4. CREATE SEMANTIC CHUNK GROUPS
# --------------------------------------------------

groups = []

# Subsection 1: retain the section heading and subsection.
groups.append(
    (1, 1, subsections[1])
)


# Subsection 2:
# (a)-(b): notice and response.
# (c)-(d): laboratory testing and required deposit.
# (e)-(g): laboratory report, objections and hearing.

preamble, clauses = extract_clauses(
    subsections[2],
    list("abcdefg")
)

if list(clauses.keys()) != list("abcdefg"):
    raise ValueError("Unexpected clause structure in subsection 2.")

groups.append(
    (2, 1, preamble + "\n" + clauses["a"] + "\n" + clauses["b"])
)

groups.append(
    (2, 2, clauses["c"] + "\n" + clauses["d"])
)

groups.append(
    (2, 3, clauses["e"] + "\n" + clauses["f"] + "\n" + clauses["g"])
)


# Subsection 3:
# Introductory text + (a).
# (b)-(c), retaining nested (i) and (ii).

preamble, clauses = extract_clauses(
    subsections[3],
    list("abc")
)

if list(clauses.keys()) != list("abc"):
    raise ValueError("Unexpected clause structure in subsection 3.")

groups.append(
    (3, 1, preamble + "\n" + clauses["a"])
)

groups.append(
    (3, 2, clauses["b"] + "\n" + clauses["c"])
)


# Subsections 4-8: keep complete.
for number in range(4, 9):
    groups.append(
        (number, 1, subsections[number])
    )


# Subsection 9:
# Keep the complete civil court powers provision together.
# Its alphabetic clauses form one coherent legal list.

groups.append(
    (9, 1, subsections[9])
)


# Subsections 10-12: keep complete.
for number in range(10, 13):
    groups.append(
        (number, 1, subsections[number])
    )


# --------------------------------------------------
# 5. GENERATE CHUNKS
# --------------------------------------------------

output = []

for subsection_number, chunk_number, chunk_text in groups:

    chunk = {
        "chunk_id": (
            f"CPA_2019_S038_SUB{subsection_number:02d}"
            f"_C{chunk_number:02d}"
        ),

        "chunk_type": "legal_subsection",

        "section_number": 38,
        "section_title": source["section_title"],

        "chapter": source["chapter"],
        "chapter_title": source["chapter_title"],

        "subsection_number": subsection_number,
        "subsection_chunk_number": chunk_number,

        "text": chunk_text.strip(),

        "footnote_ids": source.get("footnote_ids", []),

        "source_document": source["source_document"],
        "source_version": source["source_version"],
        "source_pages": source["source_pages"],
    }

    output.append(chunk)


# --------------------------------------------------
# 6. VALIDATE BASIC STRUCTURE
# --------------------------------------------------

ids = [chunk["chunk_id"] for chunk in output]

if len(ids) != len(set(ids)):
    raise ValueError("Duplicate chunk IDs detected.")

if any(not chunk["text"].strip() for chunk in output):
    raise ValueError("Empty chunks detected.")

if any(chunk["section_number"] != 38 for chunk in output):
    raise ValueError("Incorrect section number detected.")


# --------------------------------------------------
# 7. SAVE OUTPUT
# --------------------------------------------------

with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(
        output,
        file,
        ensure_ascii=False,
        indent=2
    )


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 60)
print("SECTION 38 CHUNK GENERATION COMPLETE")
print("=" * 60)

print(f"Original words: {len(text.split())}")
print(f"Total chunks: {len(output)}")
print(f"Unique IDs: {len(set(ids))}")
print(f"Empty chunks: {sum(not c['text'].strip() for c in output)}")

print("\nINDIVIDUAL CHUNK DETAILS")
print("-" * 60)

for chunk in output:
    print(
        f"{chunk['chunk_id']} | "
        f"{len(chunk['text'].split())} words"
    )

print("\nOutput:")
print(OUTPUT_FILE)