import json
from pathlib import Path
from transformers import AutoTokenizer

SOURCE_PATH = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

INTEGRATED_PATH = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_cdrc_integrated.json"
)

CHUNK_ID = "CDRC_2020_R010_C01"

tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

def load_chunk(path):
    with open(path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    matches = [
        chunk for chunk in chunks
        if chunk.get("chunk_id") == CHUNK_ID
    ]

    if len(matches) != 1:
        raise ValueError(
            f"{path}: Expected exactly one matching chunk, "
            f"found {len(matches)}"
        )

    return matches[0]

source = load_chunk(SOURCE_PATH)
integrated = load_chunk(INTEGRATED_PATH)

print("=" * 85)
print("RULE 10 SOURCE VS INTEGRATED TOKEN COUNT")
print("=" * 85)

for label, chunk in [
    ("Original CDRC collection", source),
    ("Integrated master KB", integrated)
]:
    actual = len(
        tokenizer.encode(
            chunk["text"],
            add_special_tokens=True
        )
    )

    print(f"\n{label}")
    print("-" * 85)
    print("Stored token count:", chunk.get("token_count"))
    print("Actual MiniLM count:", actual)
    print("Text length:", len(chunk["text"]))
    print("Text identical to source:",
          chunk["text"] == source["text"])

print("\n" + "=" * 85)
print("COMPARISON")
print("=" * 85)

print("Source and integrated text identical:",
      source["text"] == integrated["text"])

print("Source and integrated token_count identical:",
      source.get("token_count") == integrated.get("token_count"))

print("\nNo files were modified.")