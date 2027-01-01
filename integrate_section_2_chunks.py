import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MASTER_FILE = (
    BASE_DIR / "data/knowledge_base/chunks/all_legal_chunks.json"
)

SECTION_2_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_act_section_2_chunks.json"
)

OUTPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/all_legal_chunks_section_2_integrated.json"
)


def load_json(path):
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def main():
    master_chunks = load_json(MASTER_FILE)
    section_2_chunks = load_json(SECTION_2_FILE)

    original_section_2 = [
        chunk for chunk in master_chunks
        if chunk["chunk_id"] == "CPA_2019_S002"
    ]

    if len(original_section_2) != 1:
        raise ValueError("Expected exactly one original Section 2 chunk.")

    if len(section_2_chunks) != 59:
        raise ValueError(
            f"Expected 59 Section 2 chunks, found {len(section_2_chunks)}."
        )

    if any(chunk["section_number"] != 2 for chunk in section_2_chunks):
        raise ValueError("Unexpected section number in replacement chunks.")

    if len({c["chunk_id"] for c in section_2_chunks}) != 59:
        raise ValueError("Duplicate IDs found in Section 2 chunks.")

    integrated_chunks = []

    for chunk in master_chunks:
        if chunk["chunk_id"] == "CPA_2019_S002":
            integrated_chunks.extend(section_2_chunks)
        else:
            integrated_chunks.append(chunk)

    ids = [chunk["chunk_id"] for chunk in integrated_chunks]

    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chunk IDs in integrated knowledge base.")

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            integrated_chunks,
            file,
            ensure_ascii=False,
            indent=2
        )

    print("SECTION 2 INTEGRATION COMPLETE")
    print("=" * 55)
    print(f"Original chunks: {len(master_chunks)}")
    print(f"Replacement chunks: {len(section_2_chunks)}")
    print(f"Integrated chunks: {len(integrated_chunks)}")
    print(f"Unique IDs: {len(set(ids))}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()