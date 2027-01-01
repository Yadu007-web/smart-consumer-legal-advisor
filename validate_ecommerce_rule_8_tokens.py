import json
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

CHUNK_FILE = (
    BASE_DIR / "data" / "knowledge_base" / "chunks"
    / "consumer_protection_ecommerce_rule_8_chunks.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

with open(CHUNK_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

print("E-COMMERCE RULE 8 MINILM TOKEN ANALYSIS")
print("=" * 60)

for chunk in chunks:
    tokens = tokenizer(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    count = len(tokens)

    print(f"{chunk['chunk_id']} | {count} tokens")

    if count > 256:
        raise ValueError("Chunk exceeds MiniLM hard token limit.")

print("\nTOKEN ANALYSIS PASSED")