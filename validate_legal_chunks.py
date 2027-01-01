import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

SOURCE_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "consumer_protection_act_sections_cleaned.json"
)

CHUNK_FILE = (
    PROJECT_ROOT / "data" / "knowledge_base"
    / "chunks" / "consumer_protection_act_chunks.json"
)


def main():
    with open(SOURCE_FILE, encoding="utf-8") as f:
        sections = json.load(f)

    with open(CHUNK_FILE, encoding="utf-8") as f:
        chunks = json.load(f)

    print("Source sections:", len(sections))
    print("Generated chunks:", len(chunks))

    expected_ids = [
        f"CPA_2019_S{x:03d}"
        for x in range(1, 108)
    ]

    actual_ids = [c["chunk_id"] for c in chunks]

    print("Unique chunk IDs:", len(set(actual_ids)))
    print("Correct chunk IDs:", actual_ids == expected_ids)

    mismatches = []

    for section, chunk in zip(sections, chunks):
        if section["full_text"] != chunk["text"]:
            mismatches.append(section["section_number"])

    print("Text mismatches:", mismatches)

    missing_fields = []

    required = [
        "chunk_id",
        "chunk_type",
        "section_number",
        "section_title",
        "chapter",
        "chapter_title",
        "text",
        "footnote_ids",
        "source_document",
        "source_version",
        "source_pages"
    ]

    for chunk in chunks:
        missing = [
            field for field in required
            if field not in chunk
        ]

        if missing:
            missing_fields.append(
                (chunk["chunk_id"], missing)
            )

    print("Missing fields:", missing_fields)

    print(
        "Empty chunks:",
        [c["chunk_id"] for c in chunks if not c["text"].strip()]
    )

    print("\nCHUNK VALIDATION COMPLETE")


if __name__ == "__main__":
    main()