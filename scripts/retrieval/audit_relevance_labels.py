import json
from pathlib import Path

from evaluate_semantic_retrieval import TEST_CASES


def find_project_root():
    current = Path(__file__).resolve()

    for parent in current.parents:
        if (
            parent / "data" / "knowledge_base" / "chunks"
        ).exists():
            return parent

    raise FileNotFoundError("Project root not found.")


ROOT = find_project_root()

KB_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "all_legal_chunks_rule_8_integrated.json"
)


def main():
    with open(KB_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    chunk_map = {
        chunk.get("chunk_id"): chunk
        for chunk in chunks
        if chunk.get("chunk_id")
    }

    print("=" * 70)
    print("RELEVANCE LABEL AUDIT")
    print("=" * 70)

    missing_ids = set()
    verified_ids = set()

    for number, test in enumerate(TEST_CASES, start=1):
        print(f"\nQUERY {number}")
        print("-" * 70)
        print(test["query"])

        for chunk_id in test["relevant_ids"]:

            chunk = chunk_map.get(chunk_id)

            if chunk is None:
                print(f"\nMISSING: {chunk_id}")
                missing_ids.add(chunk_id)
                continue

            verified_ids.add(chunk_id)

            title = (
                chunk.get("section_title")
                or chunk.get("rule_title")
                or chunk.get("title")
                or "No title"
            )

            print(f"\nFOUND: {chunk_id}")
            print("Title:", title)
            print("Type:", chunk.get("chunk_type"))
            print("Text:")
            print(chunk.get("text", "")[:1000])

    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    print("Unique expected IDs:", len(verified_ids) + len(missing_ids))
    print("Existing expected IDs:", len(verified_ids))
    print("Missing expected IDs:", len(missing_ids))

    if missing_ids:
        print("\nMissing IDs:")
        for chunk_id in sorted(missing_ids):
            print(chunk_id)

    print("\nAUDIT COMPLETED")


if __name__ == "__main__":
    main()