import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_v1.json"
)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    text_map = defaultdict(list)

    for chunk in chunks:
        normalized_text = chunk.get("text", "").strip()

        text_map[normalized_text].append(chunk)

    duplicates = {
        text: records
        for text, records in text_map.items()
        if len(records) > 1
    }

    print("=" * 75)
    print("INTEGRATED KB DUPLICATE TEXT INVESTIGATION")
    print("=" * 75)

    print("Total chunks:", len(chunks))
    print("Duplicate text groups:", len(duplicates))

    for index, (text, records) in enumerate(
        duplicates.items(), start=1
    ):
        print(f"\nDUPLICATE GROUP {index}")
        print("-" * 75)

        for chunk in records:
            print("Chunk ID:", chunk.get("chunk_id"))
            print("Chunk type:", chunk.get("chunk_type"))
            print("Source:", chunk.get("source_document"))

            metadata = chunk.get("generalqa_metadata")

            if metadata:
                print(
                    "Source entry:",
                    metadata.get("source_entry_id")
                )

                print(
                    "Question:",
                    metadata.get("question")
                )

        print("\nShared text preview:")
        print(text[:1500])

    print("\n" + "=" * 75)
    print("INVESTIGATION COMPLETE")
    print("No files modified.")
    print("=" * 75)


if __name__ == "__main__":
    main()