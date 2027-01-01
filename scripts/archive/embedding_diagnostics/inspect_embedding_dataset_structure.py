import json
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "data/knowledge_base/chunks/integrated/"
    / "all_legal_chunks_with_generalqa_embedding_v1.json"
)


def main():

    print("=" * 75)
    print("EMBEDDING DATASET STRUCTURE INSPECTION")
    print("=" * 75)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print("\nTotal chunks:", len(chunks))
    print("Dataset type:", type(chunks).__name__)

    if not isinstance(chunks, list):
        raise ValueError("Expected a JSON list of chunks.")

    if not chunks:
        raise ValueError("Dataset is empty.")

    # Inspect fields
    all_keys = set()

    for chunk in chunks:
        all_keys.update(chunk.keys())

    print("\nFields found:")
    for key in sorted(all_keys):
        print(" -", key)

    # Chunk types
    print("\nChunk type distribution:")

    type_counts = Counter(
        chunk.get("chunk_type", "UNKNOWN")
        for chunk in chunks
    )

    for name, count in sorted(type_counts.items()):
        print(f"{name}: {count}")

    # Parent-child relationships
    children = [
        chunk for chunk in chunks
        if chunk.get("parent_chunk_id")
    ]

    print("\nChunks with parent_chunk_id:", len(children))

    # Duplicate IDs
    ids = [chunk.get("chunk_id") for chunk in chunks]

    print("Missing IDs:", sum(x is None for x in ids))
    print("Unique IDs:", len(set(ids)))
    print("Duplicate IDs:", len(ids) - len(set(ids)))

    # Show representative chunks
    print("\n" + "=" * 75)
    print("SAMPLE CHUNKS")
    print("=" * 75)

    samples = []

    # First ordinary chunk
    samples.append(chunks[0])

    # First existing child chunk
    child = next(
        (c for c in chunks if c.get("parent_chunk_id")),
        None
    )

    if child:
        samples.append(child)

    # First GeneralQA chunk
    generalqa = next(
        (
            c for c in chunks
            if "GENERALQA" in str(c.get("chunk_id", ""))
        ),
        None
    )

    if generalqa:
        samples.append(generalqa)

    for index, chunk in enumerate(samples, start=1):

        print(f"\nSAMPLE {index}")
        print("-" * 75)

        print(json.dumps(
            chunk,
            ensure_ascii=False,
            indent=2
        )[:5000])

    print("\nInspection completed.")
    print("No files were modified.")


if __name__ == "__main__":
    main()