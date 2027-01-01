from pathlib import Path
import json
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_act_section_2_chunks.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SOFT_LIMIT = 200
MAX_TOKENS = 256


def main():
    print("Loading MiniLM tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    results = []

    for chunk in chunks:
        encoded = tokenizer(
            chunk["text"],
            add_special_tokens=True,
            truncation=False
        )

        token_count = len(encoded["input_ids"])

        results.append({
            "chunk_id": chunk["chunk_id"],
            "tokens": token_count
        })

    print("\nMINILM TOKEN ANALYSIS")
    print("=" * 65)

    print("Total chunks:", len(results))
    print("Soft target:", SOFT_LIMIT)
    print("Model maximum:", MAX_TOKENS)

    print("\nCHUNKS EXCEEDING 200 TOKENS")
    print("-" * 65)

    soft_exceeded = [
        item for item in results
        if item["tokens"] > SOFT_LIMIT
    ]

    if soft_exceeded:
        for item in soft_exceeded:
            print(f"{item['chunk_id']} | {item['tokens']} tokens")
    else:
        print("None")

    print("\nCHUNKS EXCEEDING 256 TOKENS")
    print("-" * 65)

    hard_exceeded = [
        item for item in results
        if item["tokens"] > MAX_TOKENS
    ]

    if hard_exceeded:
        for item in hard_exceeded:
            print(f"{item['chunk_id']} | {item['tokens']} tokens")
    else:
        print("None")

    print("\nTOKEN DISTRIBUTION")
    print("-" * 65)

    print("Minimum:", min(x["tokens"] for x in results))
    print("Maximum:", max(x["tokens"] for x in results))
    print(
        "Average:",
        round(sum(x["tokens"] for x in results) / len(results), 2)
    )

    print("\nFINAL RESULT")
    print("-" * 65)

    if hard_exceeded:
        print("TOKEN VALIDATION FAILED: Some chunks exceed 256 tokens.")
    else:
        print("TOKEN VALIDATION PASSED: No truncation expected.")

    if soft_exceeded:
        print("Review chunks exceeding the 200-token soft target.")
    else:
        print("All chunks are within the 200-token soft target.")


if __name__ == "__main__":
    main()