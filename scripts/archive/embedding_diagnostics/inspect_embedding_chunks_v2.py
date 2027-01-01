import json
from pathlib import Path
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data/knowledge_base/chunks/integrated/"
    "all_legal_chunks_with_generalqa_embedding_v1.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

TARGET_LIMIT = 220


def main():

    print("=" * 75)
    print("EMBEDDING CHUNK SIZE INSPECTION V2")
    print("=" * 75)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    oversized = []
    near_limit = []

    for chunk in chunks:

        token_count = len(
            tokenizer(
                chunk["text"],
                add_special_tokens=True,
                truncation=False
            )["input_ids"]
        )

        if token_count > TARGET_LIMIT:

            oversized.append({
                "chunk_id": chunk["chunk_id"],
                "parent_chunk_id": chunk.get("parent_chunk_id"),
                "token_count": token_count,
                "text": chunk["text"]
            })

        elif token_count >= 190:

            near_limit.append({
                "chunk_id": chunk["chunk_id"],
                "token_count": token_count
            })

    print("\nTotal chunks:", len(chunks))
    print("Target maximum:", TARGET_LIMIT)
    print("Chunks exceeding target:", len(oversized))
    print("Chunks between 190 and 220:", len(near_limit))

    print("\n" + "=" * 75)
    print("OVERSIZED CHUNKS")
    print("=" * 75)

    for item in oversized:

        print("\nID:", item["chunk_id"])
        print("Parent:", item["parent_chunk_id"])
        print("Tokens:", item["token_count"])
        print("-" * 70)
        print(item["text"])

    print("\n" + "=" * 75)
    print("CHUNKS NEAR TARGET LIMIT")
    print("=" * 75)

    for item in near_limit:
        print(
            f'{item["chunk_id"]}: '
            f'{item["token_count"]} tokens'
        )

    print("\nInspection complete.")


if __name__ == "__main__":
    main()