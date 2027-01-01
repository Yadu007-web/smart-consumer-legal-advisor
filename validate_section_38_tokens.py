import json
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_act_section_38_chunks.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SOFT_LIMIT = 200
MAX_TOKENS = 256

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

results = []

for chunk in chunks:
    tokens = tokenizer(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    results.append({
        "chunk_id": chunk["chunk_id"],
        "tokens": len(tokens)
    })

print("=" * 65)
print("SECTION 38 MINILM TOKEN ANALYSIS")
print("=" * 65)

print(f"Total chunks: {len(results)}")
print(f"Soft target: {SOFT_LIMIT}")
print(f"Model maximum: {MAX_TOKENS}")

print("\nINDIVIDUAL CHUNK TOKEN COUNTS")
print("-" * 65)

for item in results:
    print(f"{item['chunk_id']} | {item['tokens']} tokens")

soft_exceeded = [
    item for item in results
    if item["tokens"] > SOFT_LIMIT
]

hard_exceeded = [
    item for item in results
    if item["tokens"] > MAX_TOKENS
]

token_counts = [item["tokens"] for item in results]

print("\nSUMMARY")
print("-" * 65)

print(f"Chunks exceeding 200 tokens: {len(soft_exceeded)}")
print(f"Chunks exceeding 256 tokens: {len(hard_exceeded)}")
print(f"Minimum tokens: {min(token_counts)}")
print(f"Maximum tokens: {max(token_counts)}")
print(f"Average tokens: {sum(token_counts)/len(token_counts):.2f}")

print("\nFINAL RESULT")

if not hard_exceeded:
    print("PASS: No chunks exceed MiniLM's maximum token limit.")
else:
    print("FAIL: Some chunks exceed the model maximum.")

if soft_exceeded:
    print("\nCHUNKS EXCEEDING SOFT TARGET")
    for item in soft_exceeded:
        print(f"{item['chunk_id']} | {item['tokens']} tokens")