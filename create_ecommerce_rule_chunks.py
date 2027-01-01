import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)

OUTPUT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_ecommerce_rules_chunks.json"
)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        rules = json.load(file)

    chunks = []

    for rule in rules:
        chunk = {
            "chunk_id": rule["rule_id"],
            "chunk_type": "ecommerce_rule",
            "rule_number": rule["rule_number"],
            "rule_title": rule["rule_title"],
            "text": rule["full_text"],
            "source_document": rule["source_document"],
            "source_version": rule["source_version"],
            "notification_date": rule["notification_date"],
            "notification_number": rule["notification_number"],
            "source_pages": rule["source_pages"],
        }

        chunks.append(chunk)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("E-COMMERCE CHUNK GENERATION COMPLETE")
    print("Total chunks:", len(chunks))
    print("Output:", OUTPUT_FILE)

    for chunk in chunks:
        print(
            f"{chunk['chunk_id']} | "
            f"{len(chunk['text'])} characters"
        )


if __name__ == "__main__":
    main()
    