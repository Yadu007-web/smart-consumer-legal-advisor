import json
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

INPUT_FILE = (
    BASE_DIR
    / "data/knowledge_base/chunks/consumer_protection_act_section_101_chunks.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

SOFT_LIMIT = 200
MODEL_LIMIT = 256

print("=" * 65)
print("SECTION 101 MINILM TOKEN ANALYSIS")
print("=" * 65)

print("Total chunks:", len(chunks))
print("Soft target:", SOFT_LIMIT)
print("Model maximum:", MODEL_LIMIT)

token_counts = []

print("\nINDIVIDUAL CHUNK TOKEN COUNTS")
print("-" * 65)

for chunk in chunks:

    tokens = tokenizer(
        chunk["text"],
        add_special_tokens=True,
        truncation=False
    )["input_ids"]

    count = len(tokens)
    token_counts.append(count)

    status = (
        "EXCEEDS MODEL LIMIT"
        if count > MODEL_LIMIT
        else "ABOVE SOFT TARGET"
        if count > SOFT_LIMIT
        else "OK"
    )

    print(
        f"{chunk['chunk_id']} | "
        f"{count} tokens | {status}"
    )

print("\nSUMMARY")
print("-" * 65)

print("Total chunks:", len(token_counts))
print("Average tokens:", round(sum(token_counts) / len(token_counts), 2))
print("Minimum tokens:", min(token_counts))
print("Maximum tokens:", max(token_counts))
print("Chunks above 200:", sum(x > SOFT_LIMIT for x in token_counts))
print("Chunks above 256:", sum(x > MODEL_LIMIT for x in token_counts))

print("\nVALIDATION RESULT")

if any(x > MODEL_LIMIT for x in token_counts):
    print("REVIEW REQUIRED: Some chunks exceed the model limit.")
else:
    print("TOKEN LIMIT VALIDATION PASSED")