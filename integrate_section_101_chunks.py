import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CHUNKS_DIR = BASE_DIR / "data" / "knowledge_base" / "chunks"

INPUT_FILE = (
    CHUNKS_DIR
    / "all_legal_chunks_section_38_integrated.json"
)

SECTION_101_FILE = (
    CHUNKS_DIR
    / "consumer_protection_act_section_101_chunks.json"
)

OUTPUT_FILE = (
    CHUNKS_DIR
    / "all_legal_chunks_section_101_integrated.json"
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():

    master = load_json(INPUT_FILE)
    section_101 = load_json(SECTION_101_FILE)

    original = [
        chunk for chunk in master
        if chunk["chunk_id"] == "CPA_2019_S101"
    ]

    if len(original) != 1:
        raise ValueError(
            "Expected exactly one original Section 101 chunk."
        )

    if len(section_101) != 10:
        raise ValueError(
            f"Expected 10 replacement chunks, found {len(section_101)}."
        )

    if any(
        chunk["section_number"] != 101
        for chunk in section_101
    ):
        raise ValueError("Incorrect section references detected.")

    new_chunks = []

    for chunk in master:

        if chunk["chunk_id"] == "CPA_2019_S101":
            new_chunks.extend(section_101)
        else:
            new_chunks.append(chunk)

    ids = [chunk["chunk_id"] for chunk in new_chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            new_chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("SECTION 101 INTEGRATION COMPLETE")
    print("=" * 55)

    print("Previous chunks:", len(master))
    print("Section 101 replacement chunks:", len(section_101))
    print("New total chunks:", len(new_chunks))
    print("Unique IDs:", len(set(ids)))

    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()