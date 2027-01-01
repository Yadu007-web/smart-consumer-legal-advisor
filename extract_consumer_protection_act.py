import re
import json
from pathlib import Path
from pypdf import PdfReader

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PDF_PATH = Path(
    "data/legal_sources/acts/consumer_protection_act_2019.pdf"
)

OUTPUT_PATH = Path(
    "data/processed/consumer_protection_act_sections.json"
)

SOURCE_VERSION = "As on 1 September 2026"

# --------------------------------------------------
# READ PDF PAGE BY PAGE
# --------------------------------------------------

reader = PdfReader(str(PDF_PATH))

lines = []

for page_number, page in enumerate(reader.pages, start=1):

    page_text = page.extract_text() or ""

    for line in page_text.splitlines():

        lines.append({
            "page": page_number,
            "text": line
        })

print("Total PDF pages:", len(reader.pages))

# --------------------------------------------------
# DETECT ACTUAL SECTION HEADINGS
# --------------------------------------------------

pattern = re.compile(r"^\s*(\d{1,3})\.\s+(.+)")

section_starts = []
expected_number = 1

for index, item in enumerate(lines):

    match = pattern.match(item["text"])

    if not match:
        continue

    number = int(match.group(1))
    heading = match.group(2).strip()

    if expected_number == 1:

        if (
            number == 1
            and "Short title" in heading
            and item["page"] >= 6
        ):
            section_starts.append({
                "number": number,
                "index": index,
                "page": item["page"],
                "heading": heading
            })

            expected_number = 2

        continue

    if number == expected_number:

        section_starts.append({
            "number": number,
            "index": index,
            "page": item["page"],
            "heading": heading
        })

        expected_number += 1

    if expected_number == 108:
        break

# --------------------------------------------------
# VALIDATE SECTION HEADINGS
# --------------------------------------------------

if len(section_starts) != 107:
    raise ValueError(
        f"Expected 107 sections, found {len(section_starts)}"
    )

numbers = [s["number"] for s in section_starts]

if numbers != list(range(1, 108)):
    raise ValueError("Section numbering validation failed.")

print("Detected sections:", len(section_starts))

# --------------------------------------------------
# CHAPTER MAPPING
# --------------------------------------------------

def get_chapter(number):

    chapters = [
        (1, 2, "Chapter I", "Preliminary"),
        (3, 9, "Chapter II", "Consumer Protection Councils"),
        (10, 27, "Chapter III", "Central Consumer Protection Authority"),
        (28, 73, "Chapter IV", "Consumer Disputes Redressal Commission"),
        (74, 81, "Chapter V", "Mediation"),
        (82, 87, "Chapter VI", "Product Liability"),
        (88, 93, "Chapter VII", "Offences and Penalties"),
        (94, 107, "Chapter VIII", "Miscellaneous")
    ]

    for start, end, chapter, title in chapters:

        if start <= number <= end:
            return chapter, title

    return None, None

# --------------------------------------------------
# EXTRACT COMPLETE SECTION TEXT
# --------------------------------------------------

records = []

for i, section in enumerate(section_starts):

    start_index = section["index"]

    if i + 1 < len(section_starts):
        end_index = section_starts[i + 1]["index"]
    else:
        end_index = len(lines)

    section_lines = lines[start_index:end_index]

# Remove material following Section 107.
    if section["number"] == 107:

        for i, item in enumerate(section_lines):

            if "STATEMENT OF OBJECTS AND REASONS" in item["text"].upper():
                section_lines = section_lines[:i]
                break

# Remove PDF headers, page numbers and chapter headings
# that are not part of the legal section text.
    cleaned_lines = []

    for item in section_lines:

        text = item["text"].strip()

        if not text:
         continue

        if text == "IndiaCode":
            continue

        if re.fullmatch(r"\d{1,2}", text):
            continue

        if re.fullmatch(r"CHAPTER\s+[IVX]+", text, re.IGNORECASE):
            continue

        if text in [
            "PRELIMINARY",
            "CONSUMER PROTECTION COUNCILS",
            "CENTRAL CONSUMER PROTECTION AUTHORITY",
            "CONSUMER DISPUTES REDRESSAL COMMISSION",
            "MEDIATION",
            "PRODUCT LIABILITY",
            "OFFENCES AND PENALTIES",
            "MISCELLANEOUS"
        ]:
            continue

        cleaned_lines.append(text)

    full_text = "\n".join(cleaned_lines).strip()

    # Extract section title from heading.
    title = re.split(
        r"\.?—",
        section["heading"],
        maxsplit=1
    )[0].strip()

    chapter, chapter_title = get_chapter(section["number"])

    records.append({
        "section_number": section["number"],
        "section_title": title,
        "chapter": chapter,
        "chapter_title": chapter_title,
        "full_text": full_text,
        "start_page": section["page"],
        "end_page": section_lines[-1]["page"],
        "source_document": "The Consumer Protection Act, 2019",
        "source_version": SOURCE_VERSION
    })

# --------------------------------------------------
# VALIDATE EXTRACTED CONTENT
# --------------------------------------------------

for record in records:

    if not record["full_text"]:
        raise ValueError(
            f"Empty text in Section {record['section_number']}"
        )

# Important sections to inspect manually.
for number in [1, 2, 3, 34, 35, 58, 69, 107]:

    record = records[number - 1]

    print(
        f"Section {number}: "
        f"{len(record['full_text'])} characters | "
        f"Pages {record['start_page']}-{record['end_page']}"
    )

# --------------------------------------------------
# SAVE JSON
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:

    json.dump(
        records,
        file,
        ensure_ascii=False,
        indent=2
    )

print("\nEXTRACTION COMPLETE")
print("Total sections:", len(records))
print("Output:", OUTPUT_PATH)
print(
    "Total extracted characters:",
    sum(len(r["full_text"]) for r in records)
)