import json
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_act_section_39_chunks.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("SECTION 39 MINILM TOKEN ANALYSIS")
print("=" * 65)

token_counts = []

for chunk in chunks:
    tokens = len(
        tokenizer.encode(
            chunk["text"],
            add_special_tokens=True,
            truncation=False
        )
    )

    token_counts.append(tokens)

    print(
        chunk["chunk_id"],
        "| Tokens:", tokens
    )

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