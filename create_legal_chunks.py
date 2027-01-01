import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "consumer_protection_act_sections_cleaned.json"
)

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "knowledge_base"
    / "chunks"
    / "consumer_protection_act_chunks.json"
)


def create_chunk(section):
    section_number = section["section_number"]

    return {
        "chunk_id": f"CPA_2019_S{section_number:03d}",
        "chunk_type": "legal_section",
        "section_number": section_number,
        "section_title": section["section_title"],
        "chapter": section["chapter"],
        "chapter_title": section["chapter_title"],
        "text": section["full_text"],
        "footnote_ids": section["footnote_ids"],
        "source_document": section["source_document"],
        "source_version": section["source_version"],
        "source_pages": {
            "start": section["start_page"],
            "end": section["end_page"]
        }
    }


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        sections = json.load(file)

    chunks = [
        create_chunk(section)
        for section in sections
    ]

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("LEGAL CHUNK GENERATION COMPLETE")
    print("Total sections:", len(sections))
    print("Total chunks:", len(chunks))
    print("Output:", OUTPUT_FILE)

    print("\nFirst chunk:")
    print(json.dumps(chunks[0], indent=2, ensure_ascii=False))

    print("\nLast chunk ID:", chunks[-1]["chunk_id"])


if __name__ == "__main__":
    main()