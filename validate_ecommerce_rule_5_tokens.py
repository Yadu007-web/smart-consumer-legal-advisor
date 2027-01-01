import json
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

CHUNK_FILE = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_ecommerce_rule_5_chunks.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

with open(CHUNK_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("E-COMMERCE RULE 5 MINILM TOKEN ANALYSIS")
print("=" * 65)

token_counts = []

for chunk in chunks:
    tokens = tokenizer(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    count = len(tokens)
    token_counts.append(count)

    print(
        f"{chunk['chunk_id']} | Tokens: {count}"
    )

print("\nSUMMARY")
print("-" * 65)

print(f"Total chunks: {len(chunks)}")
print(f"Average tokens: {sum(token_counts) / len(token_counts):.2f}")
print(f"Minimum tokens: {min(token_counts)}")
print(f"Maximum tokens: {max(token_counts)}")
print(f"Above soft target (200): {sum(t > 200 for t in token_counts)}")
print(f"Above model maximum (256): {sum(t > 256 for t in token_counts)}")

print("\nTOKEN LIMIT VALIDATION")

if max(token_counts) <= 256:
    print("TOKEN LIMIT VALIDATION PASSED")
else:
    print("TOKEN LIMIT VALIDATION FAILED")
    raise AssertionError("One or more chunks exceed 256 tokens.")