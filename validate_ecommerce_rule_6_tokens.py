import json
from pathlib import Path
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent

CHUNK_FILE = (
    BASE_DIR
    / "data"
    / "knowledge_base"
    / "chunks"
    / "consumer_protection_ecommerce_rule_6_chunks.json"
)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SOFT_TARGET = 200
MODEL_MAX_TOKENS = 256

# --------------------------------------------------
# LOAD CHUNKS
# --------------------------------------------------

with open(CHUNK_FILE, "r", encoding="utf-8") as file:
    chunks = json.load(file)

# --------------------------------------------------
# LOAD TOKENIZER
# --------------------------------------------------

print("Loading MiniLM tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# --------------------------------------------------
# TOKEN ANALYSIS
# --------------------------------------------------

token_counts = []

print("\n" + "=" * 70)
print("E-COMMERCE RULE 6 MINILM TOKEN ANALYSIS")
print("=" * 70)

print(f"Total chunks: {len(chunks)}")
print(f"Soft target: {SOFT_TARGET}")
print(f"Model maximum: {MODEL_MAX_TOKENS}")

print("\nINDIVIDUAL CHUNK TOKEN COUNTS")
print("-" * 70)

for chunk in chunks:

    tokens = tokenizer.encode(
        chunk["text"],
        add_special_tokens=True
    )

    count = len(tokens)
    token_counts.append(count)

    print(
        f"{chunk['chunk_id']} | "
        f"{count} tokens | "
        f"{chunk['chunk_description']}"
    )

# --------------------------------------------------
# STATISTICS
# --------------------------------------------------

print("\n" + "=" * 70)
print("TOKEN STATISTICS")
print("=" * 70)

print(f"Average tokens: {sum(token_counts) / len(token_counts):.2f}")
print(f"Minimum tokens: {min(token_counts)}")
print(f"Maximum tokens: {max(token_counts)}")

above_soft = [
    chunks[i]["chunk_id"]
    for i, count in enumerate(token_counts)
    if count > SOFT_TARGET
]

above_max = [
    chunks[i]["chunk_id"]
    for i, count in enumerate(token_counts)
    if count > MODEL_MAX_TOKENS
]

print(f"\nChunks exceeding soft target ({SOFT_TARGET}): {len(above_soft)}")

for chunk_id in above_soft:
    print(chunk_id)

print(
    f"\nChunks exceeding model maximum "
    f"({MODEL_MAX_TOKENS}): {len(above_max)}"
)

for chunk_id in above_max:
    print(chunk_id)

# --------------------------------------------------
# FINAL RESULT
# --------------------------------------------------

print("\n" + "=" * 70)
print("TOKEN VALIDATION RESULT")
print("=" * 70)

if above_max:
    print("TOKEN VALIDATION FAILED")
    raise ValueError("Some chunks exceed MiniLM's token limit.")

print("TOKEN VALIDATION PASSED")

if above_soft:
    print("Review chunks exceeding the soft target.")
else:
    print("All chunks are within the soft target.")