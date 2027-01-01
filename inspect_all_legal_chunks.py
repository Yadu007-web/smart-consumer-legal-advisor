import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "all_legal_chunks.json"
)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    print("LEGAL KNOWLEDGE BASE INSPECTION")
    print("=" * 45)

    print("Total chunks:", len(chunks))

    chunk_types = Counter(
        chunk.get("chunk_type", "Unknown")
        for chunk in chunks
    )

    print("\nCHUNKS BY TYPE")

    for chunk_type, count in chunk_types.items():
        print(f"{chunk_type}: {count}")

    source_documents = Counter(
        chunk.get("source_document", "Unknown")
        for chunk in chunks
    )

    print("\nCHUNKS BY SOURCE")

    for source, count in source_documents.items():
        print(f"{source}: {count}")

    chunk_ids = [chunk["chunk_id"] for chunk in chunks]

    print("\nID VALIDATION")
    print("Unique IDs:", len(set(chunk_ids)))
    print("Duplicate IDs:", len(chunk_ids) - len(set(chunk_ids)))

    print("\nTEXT VALIDATION")
    empty_chunks = [
        chunk["chunk_id"]
        for chunk in chunks
        if not chunk.get("text", "").strip()
    ]

    print("Empty chunks:", empty_chunks)

    print("\nSAMPLE ACT CHUNK")

    act_chunk = next(
        (
            chunk for chunk in chunks
            if chunk.get("chunk_type") == "legal_section"
        ),
        None
    )

    if act_chunk:
        print("ID:", act_chunk["chunk_id"])
        print("Section:", act_chunk.get("section_number"))
        print("Title:", act_chunk.get("section_title"))
        print("Source:", act_chunk.get("source_document"))
        print("Text preview:", act_chunk["text"][:250])

    print("\nSAMPLE E-COMMERCE CHUNK")

    ecommerce_chunk = next(
        (
            chunk for chunk in chunks
            if chunk.get("chunk_type") == "ecommerce_rule"
        ),
        None
    )

    if ecommerce_chunk:
        print("ID:", ecommerce_chunk["chunk_id"])
        print("Rule:", ecommerce_chunk.get("rule_number"))
        print("Title:", ecommerce_chunk.get("rule_title"))
        print("Source:", ecommerce_chunk.get("source_document"))
        print("Text preview:", ecommerce_chunk["text"][:250])

    print("\nINSPECTION COMPLETE")


if __name__ == "__main__":
    main()