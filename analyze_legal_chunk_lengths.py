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

    print("LEGAL CHUNK LENGTH ANALYSIS")
    print("=" * 50)

    lengths = []

    for chunk in chunks:
        text = chunk.get("text", "")

        record = {
            "chunk_id": chunk["chunk_id"],
            "chunk_type": chunk["chunk_type"],
            "title": chunk.get("section_title")
                     or chunk.get("rule_title"),
            "characters": len(text),
            "words": len(text.split()),
        }

        lengths.append(record)

    lengths.sort(
        key=lambda item: item["characters"],
        reverse=True
    )

    print("Total chunks:", len(chunks))

    print("\nTOP 15 LONGEST CHUNKS")
    print("-" * 80)

    for item in lengths[:15]:
        print(
            f"{item['chunk_id']} | "
            f"{item['characters']} characters | "
            f"{item['words']} words | "
            f"{item['title']}"
        )

    print("\nCHUNK SIZE DISTRIBUTION")
    print("-" * 50)

    ranges = [
        (0, 1000),
        (1000, 3000),
        (3000, 5000),
        (5000, 10000),
        (10000, float("inf")),
    ]

    for lower, upper in ranges:
        count = sum(
            1 for item in lengths
            if lower <= item["characters"] < upper
        )

        label = (
            f"{lower}+"
            if upper == float("inf")
            else f"{lower}-{int(upper)}"
        )

        print(f"{label} characters: {count}")

    print("\nCHUNKS REQUIRING ATTENTION")
    print("-" * 50)

    for item in lengths:
        if item["characters"] > 1000:
            print(
                f"{item['chunk_id']} | "
                f"{item['characters']} characters"
            )

    print("\nANALYSIS COMPLETE")


if __name__ == "__main__":
    main()