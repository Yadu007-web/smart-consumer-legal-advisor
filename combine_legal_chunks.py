import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

CHUNK_DIR = ROOT / "data" / "knowledge_base" / "chunks"

ACT_FILE = CHUNK_DIR / "consumer_protection_act_chunks_enriched.json"

ECOMMERCE_FILE = (
    CHUNK_DIR / "consumer_protection_ecommerce_rules_chunks.json"
)

OUTPUT_FILE = CHUNK_DIR / "all_legal_chunks.json"


def main():
    with open(ACT_FILE, "r", encoding="utf-8") as file:
        act_chunks = json.load(file)

    with open(ECOMMERCE_FILE, "r", encoding="utf-8") as file:
        ecommerce_chunks = json.load(file)

    all_chunks = act_chunks + ecommerce_chunks

    chunk_ids = [chunk["chunk_id"] for chunk in all_chunks]

    duplicate_ids = sorted({
        chunk_id
        for chunk_id in chunk_ids
        if chunk_ids.count(chunk_id) > 1
    })

    if duplicate_ids:
        print("ERROR: Duplicate chunk IDs found:", duplicate_ids)
        return

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            all_chunks,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("LEGAL KNOWLEDGE BASE COMBINATION COMPLETE")
    print("Consumer Protection Act chunks:", len(act_chunks))
    print("E-Commerce Rules chunks:", len(ecommerce_chunks))
    print("Total chunks:", len(all_chunks))
    print("Unique chunk IDs:", len(set(chunk_ids)))
    print("Duplicate IDs:", duplicate_ids)
    print("Output:", OUTPUT_FILE)


if __name__ == "__main__":
    main()