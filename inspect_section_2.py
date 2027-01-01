import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "all_legal_chunks.json"
)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    section = next(
        chunk for chunk in chunks
        if chunk["chunk_id"] == "CPA_2019_S002"
    )

    print("SECTION 2 INSPECTION")
    print("=" * 60)

    print("Title:", section["section_title"])
    print("Characters:", len(section["text"]))
    print("\nFULL SECTION TEXT:\n")

    print(section["text"])


if __name__ == "__main__":
    main()