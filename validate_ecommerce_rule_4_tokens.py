import json
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_ecommerce_rule_4_chunks.json"
)

tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("E-COMMERCE RULE 4 MINILM TOKEN ANALYSIS")
print("=" * 65)

token_counts = []

for chunk in chunks:
    count = len(
        tokenizer.encode(
            chunk["text"],
            add_special_tokens=True,
            truncation=False
        )
    )

    token_counts.append(count)

    print(chunk["chunk_id"], "| Tokens:", count)

print("\nSUMMARY")
print("-" * 65)
print("Total chunks:", len(chunks))
print("Average tokens:", round(sum(token_counts) / len(token_counts), 2))
print("Minimum tokens:", min(token_counts))
print("Maximum tokens:", max(token_counts))
print("Above soft target (200):", sum(t > 200 for t in token_counts))
print("Above model maximum (256):", sum(t > 256 for t in token_counts))

assert all(t <= 256 for t in token_counts)

print("\nTOKEN LIMIT VALIDATION PASSED")