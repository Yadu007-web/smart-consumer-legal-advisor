import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent

MASTER_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "all_legal_chunks.json"
)

CHUNK_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_act_section_2_chunks.json"
)


def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def main():
    with open(MASTER_FILE, "r", encoding="utf-8") as file:
        master = json.load(file)

    with open(CHUNK_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    original = next(
        item for item in master
        if item["chunk_id"] == "CPA_2019_S002"
    )

    original_text = original["text"]

    # Extract original definitions
    pattern = re.compile(r"(?m)^\((\d{1,2})\)\s+")
    matches = list(pattern.finditer(original_text))

    original_definitions = {}

    for index, match in enumerate(matches):
        number = int(match.group(1))

        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(original_text)
        )

        original_definitions[number] = original_text[start:end].strip()

    grouped = {}

    for chunk in chunks:
        number = chunk["definition_number"]
        grouped.setdefault(number, []).append(chunk)

    print("\nSECTION 2 CHUNK VALIDATION")
    print("=" * 60)

    print("Original definitions:", len(original_definitions))
    print("Generated chunks:", len(chunks))
    print("Unique chunk IDs:", len(set(c["chunk_id"] for c in chunks)))

    print("\nTEXT PRESERVATION")
    print("-" * 60)

    failed = []

    for number, original_text in original_definitions.items():

        parts = sorted(
            grouped.get(number, []),
            key=lambda x: x["definition_chunk_number"]
        )

        reconstructed = "\n".join(
            part["text"] for part in parts
        )

        passed = normalize(original_text) == normalize(reconstructed)

        print(
            f"Definition {number:02d}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

        if not passed:
            failed.append(number)

    print("\nCHUNK LENGTH ANALYSIS")
    print("-" * 60)

    for chunk in chunks:
        words = len(chunk["text"].split())
        print(
            f"{chunk['chunk_id']} | "
            f"{len(chunk['text'])} characters | "
            f"{words} words"
        )

    print("\nSTRUCTURAL VALIDATION")
    print("-" * 60)

    expected_numbers = set(range(1, 48))
    actual_numbers = set(grouped.keys())

    print("All definitions present:", actual_numbers == expected_numbers)

    duplicate_ids = (
        len(chunks) != len(set(c["chunk_id"] for c in chunks))
    )

    print("Duplicate IDs:", duplicate_ids)

    empty_chunks = [
        c["chunk_id"] for c in chunks
        if not c["text"].strip()
    ]

    print("Empty chunks:", len(empty_chunks))

    print("\nFINAL RESULT")
    print("-" * 60)

    if (
        not failed
        and actual_numbers == expected_numbers
        and not duplicate_ids
        and not empty_chunks
    ):
        print("TEXT PRESERVATION VALIDATION PASSED")
    else:
        print("VALIDATION FAILED")
        print("Definitions with text mismatches:", failed)


if __name__ == "__main__":
    main()