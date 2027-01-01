import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_2_integrated.json"
)

SECTION_38_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_act_section_38_chunks.json"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_38_integrated.json"
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():

    master = load_json(INPUT_FILE)
    section_38 = load_json(SECTION_38_FILE)

    original = [
        c for c in master
        if c["chunk_id"] == "CPA_2019_S038"
    ]

    if len(original) != 1:
        raise ValueError("Expected exactly one original Section 38 chunk.")

    if len(section_38) != 15:
        raise ValueError(
            f"Expected 15 replacement chunks, found {len(section_38)}."
        )

    if any(c["section_number"] != 38 for c in section_38):
        raise ValueError("Incorrect section number detected.")

    new_chunks = []

    for chunk in master:

        if chunk["chunk_id"] == "CPA_2019_S038":
            new_chunks.extend(section_38)
        else:
            new_chunks.append(chunk)

    ids = [c["chunk_id"] for c in new_chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs detected.")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            new_chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("SECTION 38 INTEGRATION COMPLETE")
    print("=" * 55)
    print(f"Previous chunks: {len(master)}")
    print(f"Section 38 replacement chunks: {len(section_38)}")
    print(f"New total chunks: {len(new_chunks)}")
    print(f"Unique IDs: {len(set(ids))}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()