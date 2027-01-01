import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

SOURCE_FILE = (
    ROOT / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

CHUNK_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_ecommerce_rules_chunks.json"
)


def main():
    with open(SOURCE_FILE, "r", encoding="utf-8") as file:
        source_rules = json.load(file)

    with open(CHUNK_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    source_map = {
        rule["rule_id"]: rule
        for rule in source_rules
    }

    print("E-COMMERCE CHUNK VALIDATION")
    print("Source rules:", len(source_rules))
    print("Generated chunks:", len(chunks))

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    print("Unique chunk IDs:", len(set(chunk_ids)))

    expected_ids = set(source_map.keys())
    actual_ids = set(chunk_ids)

    print("Correct chunk IDs:", expected_ids == actual_ids)

    text_mismatches = []

    for chunk in chunks:
        source = source_map.get(chunk["chunk_id"])

        if source is None:
            text_mismatches.append(chunk["chunk_id"])
            continue

        if chunk["text"] != source["full_text"]:
            text_mismatches.append(chunk["chunk_id"])

    print("Text mismatches:", text_mismatches)

    required_fields = [
        "chunk_id",
        "chunk_type",
        "rule_number",
        "rule_title",
        "text",
        "source_document",
        "source_version",
        "notification_date",
        "notification_number",
        "source_pages",
    ]

    missing_fields = []

    for chunk in chunks:
        for field in required_fields:
            if field not in chunk:
                missing_fields.append(
                    f"{chunk['chunk_id']}: {field}"
                )

    print("Missing fields:", missing_fields)

    empty_chunks = [
        chunk["chunk_id"]
        for chunk in chunks
        if not chunk["text"].strip()
    ]

    print("Empty chunks:", empty_chunks)

    result = (
        len(source_rules) == 8
        and len(chunks) == 8
        and len(set(chunk_ids)) == 8
        and expected_ids == actual_ids
        and not text_mismatches
        and not missing_fields
        and not empty_chunks
    )

    print("\nVALIDATION RESULT")
    print("CHUNK VALIDATION PASSED" if result else "CHUNK VALIDATION FAILED")


if __name__ == "__main__":
    main()