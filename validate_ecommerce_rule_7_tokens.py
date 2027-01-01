import json
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

CHUNK_FILE = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_ecommerce_rule_7_chunks.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SOFT_LIMIT = 200
HARD_LIMIT = 256

print("Loading MiniLM tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

with open(CHUNK_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("\n" + "=" * 70)
print("E-COMMERCE RULE 7 MINILM TOKEN ANALYSIS")
print("=" * 70)

token_counts = []

for chunk in chunks:
    tokens = tokenizer(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    count = len(tokens)
    token_counts.append(count)

    status = (
        "EXCEEDS HARD LIMIT"
        if count > HARD_LIMIT
        else "EXCEEDS SOFT TARGET"
        if count > SOFT_LIMIT
        else "OK"
    )

    print(
        f"{chunk['chunk_id']} | "
        f"{count} tokens | {status}"
    )

print("\n" + "-" * 70)
print("SUMMARY")
print("-" * 70)

print(f"Total chunks: {len(token_counts)}")
print(f"Average tokens: {sum(token_counts) / len(token_counts):.2f}")
print(f"Minimum tokens: {min(token_counts)}")
print(f"Maximum tokens: {max(token_counts)}")

print(
    f"Chunks exceeding soft target ({SOFT_LIMIT}): "
    f"{sum(t > SOFT_LIMIT for t in token_counts)}"
)

print(
    f"Chunks exceeding hard limit ({HARD_LIMIT}): "
    f"{sum(t > HARD_LIMIT for t in token_counts)}"
)

print("\nTOKEN ANALYSIS COMPLETE")