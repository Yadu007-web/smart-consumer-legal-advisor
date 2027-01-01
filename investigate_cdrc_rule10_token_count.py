
import json
from pathlib import Path
from transformers import AutoTokenizer

KB_PATH = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_cdrc_integrated.json"
)

CHUNK_ID = "CDRC_2020_R010_C01"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("=" * 85)
print("CDRC RULE 10 TOKEN COUNT INVESTIGATION")
print("=" * 85)

with open(KB_PATH, "r", encoding="utf-8") as f:
    chunks = json.load(f)

chunk = next(
    (c for c in chunks if c.get("chunk_id") == CHUNK_ID),
    None
)

if chunk is None:
    raise ValueError(f"Chunk not found: {CHUNK_ID}")

text = chunk["text"]
stored_count = chunk["token_count"]

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

encoded_without_special = tokenizer.encode(
    text,
    add_special_tokens=False
)

encoded_with_special = tokenizer.encode(
    text,
    add_special_tokens=True
)

tokenized_words = tokenizer.tokenize(text)

print("\n1. CHUNK METADATA")
print("-" * 85)
print("Chunk ID:", CHUNK_ID)
print("Stored token count:", stored_count)
print("Text character count:", len(text))
print("Text word count:", len(text.split()))

print("\n2. TOKEN COUNT COMPARISON")
print("-" * 85)
print("tokenizer.encode(add_special_tokens=False):",
      len(encoded_without_special))
print("tokenizer.encode(add_special_tokens=True):",
      len(encoded_with_special))
print("tokenizer.tokenize(text):", len(tokenized_words))
print("Special tokens added:",
      len(encoded_with_special) - len(encoded_without_special))

print("\n3. TOKEN SEQUENCE")
print("-" * 85)
for index, token in enumerate(tokenizer.convert_ids_to_tokens(encoded_with_special)):
    print(f"{index:03d}: {token}")

print("\n4. TEXT")
print("-" * 85)
print(text)

print("\n5. STORED COUNT VERIFICATION")
print("-" * 85)
print("Stored count:", stored_count)
print("Actual count with special tokens:", len(encoded_with_special))
print("Difference:",
      stored_count - len(encoded_with_special))

print("\nInvestigation complete.")
