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

    target_definitions = {6, 7, 37, 46, 47}

    for index, match in enumerate(matches):
        number = int(match.group(1))

        if number not in target_definitions:
            continue

        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        definition_text = text[start:end].strip()

        print("\n" + "=" * 80)
        print(f"DEFINITION {number}")
        print("=" * 80)

        for line in definition_text.splitlines():
            line = line.strip()

            if line:
                print(line)


if __name__ == "__main__":
    main()
    