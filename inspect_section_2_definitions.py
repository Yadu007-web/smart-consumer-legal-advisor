import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "all_legal_chunks.json"
)

PATTERN = re.compile(r"(?m)^\((\d{1,2})\)\s+")


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    section = next(
        chunk for chunk in chunks
        if chunk["chunk_id"] == "CPA_2019_S002"
    )

    text = section["text"]
    matches = list(PATTERN.finditer(text))

    print("SECTION 2 DEFINITION ANALYSIS")
    print("=" * 60)

    print("Definitions detected:", len(matches))

    expected = list(range(1, 48))
    detected = [int(match.group(1)) for match in matches]

    print("Sequential numbering:", detected == expected)

    print("\nINDIVIDUAL DEFINITION LENGTHS")
    print("-" * 60)

    for index, match in enumerate(matches):
        start = match.start()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        definition_text = text[start:end]

        print(
            f"Definition {int(match.group(1)):02d} | "
            f"{len(definition_text)} characters | "
            f"{len(definition_text.split())} words"
        )

    print("\nDEFINITIONS ABOVE 1000 CHARACTERS")
    print("-" * 60)

    for index, match in enumerate(matches):
        start = match.start()

        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        definition_text = text[start:end]

        if len(definition_text) > 1000:
            print(
                f"Definition {match.group(1)} | "
                f"{len(definition_text)} characters"
            )

    print("\nANALYSIS COMPLETE")


if __name__ == "__main__":
    main()