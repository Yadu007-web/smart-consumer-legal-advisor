import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "all_legal_chunks.json"
)

OUTPUT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_act_section_2_chunks.json"
)

# Main definition boundaries
DEFINITION_PATTERN = re.compile(r"(?m)^\((\d{1,2})\)\s+")


def extract_definitions(section_text):
    matches = list(DEFINITION_PATTERN.finditer(section_text))
    definitions = {}

    for index, match in enumerate(matches):
        number = int(match.group(1))

        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(section_text)
        )

        definitions[number] = section_text[start:end].strip()

    return definitions


def split_definition(number, text):
    """
    Return logical subchunks for long definitions.
    Short definitions remain intact.
    """

    if number not in {6, 7, 37, 47}:
        return [text]

    if number == 6:
        boundaries = [
            r"(?m)^\(iv\)\s+",
            r"(?m)^\(v\)\s+",
        ]

    elif number == 7:
        boundaries = [
            r"(?m)^\(ii\)\s+",
        ]

    elif number == 37:
        boundaries = [
            r"(?m)^but does not include—",
        ]

    elif number == 47:
        boundaries = [
            r"(?m)^\(g\)\s+",
            r"(?m)^\(h\)\s+",
            r"(?m)^\(i\)\s+",
            r"(?m)^\(j\)\s+",
            r"(?m)^\(ii\)\s+",
            r"(?m)^\(iii\)\s+",
            r"(?m)^\(iv\)\s+",
            r"(?m)^\(vii\)\s+",
        ]

    positions = []

    for boundary in boundaries:
        match = re.search(boundary, text)

        if not match:
            raise ValueError(
                f"Could not find boundary {boundary} "
                f"in definition {number}"
            )

        positions.append(match.start())

    positions = sorted(set(positions))

    parts = []
    start = 0

    for position in positions:
        parts.append(text[start:position].strip())
        start = position

    parts.append(text[start:].strip())

    return parts


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        master_chunks = json.load(file)

    section = next(
        chunk for chunk in master_chunks
        if chunk["chunk_id"] == "CPA_2019_S002"
    )

    definitions = extract_definitions(section["text"])

    if list(definitions.keys()) != list(range(1, 48)):
        raise ValueError("Section 2 definitions are incomplete.")

    generated_chunks = []

    for definition_number, definition_text in definitions.items():

        parts = split_definition(
            definition_number,
            definition_text
        )

        for part_index, part in enumerate(parts, start=1):

            chunk_id = (
                f"CPA_2019_S002_D{definition_number:03d}"
                f"_C{part_index:02d}"
            )

            generated_chunks.append({
                "chunk_id": chunk_id,
                "chunk_type": "legal_definition",
                "section_number": 2,
                "section_title": "Definitions",
                "chapter": section["chapter"],
                "chapter_title": section["chapter_title"],
                "definition_number": definition_number,
                "definition_chunk_number": part_index,
                "text": part,
                "footnote_ids": section.get("footnote_ids", []),
                "source_document": section["source_document"],
                "source_version": section["source_version"],
                "source_pages": section["source_pages"]
            })

    # Basic validation
    chunk_ids = [chunk["chunk_id"] for chunk in generated_chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    if any(not chunk["text"].strip() for chunk in generated_chunks):
        raise ValueError("Empty chunk detected.")

    expected_chunks = {
        6: 3,
        7: 2,
        37: 2,
        47: 9
    }

    for number, expected in expected_chunks.items():
        actual = sum(
            1 for chunk in generated_chunks
            if chunk["definition_number"] == number
        )

        if actual != expected:
            raise ValueError(
                f"Definition {number}: expected {expected} chunks, "
                f"found {actual}"
            )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            generated_chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("\nSECTION 2 CHUNK GENERATION COMPLETE")
    print("=" * 55)
    print("Definitions processed:", len(definitions))
    print("Generated chunks:", len(generated_chunks))
    print("Unique chunk IDs:", len(set(chunk_ids)))

    print("\nCHUNKS PER DEFINITION")
    print("-" * 55)

    for number in range(1, 48):
        count = sum(
            1 for chunk in generated_chunks
            if chunk["definition_number"] == number
        )
        print(f"Definition {number:02d}: {count} chunk(s)")

    print("\nOutput:", OUTPUT_FILE)
    print("\nGENERATION COMPLETE")


if __name__ == "__main__":
    main()