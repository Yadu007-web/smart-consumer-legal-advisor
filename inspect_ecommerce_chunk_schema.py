import json
from pathlib import Path

file = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_integrated.json"
)

with open(file, "r", encoding="utf-8") as f:
    chunks = json.load(f)

print("=" * 70)
print("E-COMMERCE RULE CHUNK METADATA")
print("=" * 70)

selected = [
    chunk for chunk in chunks
    if chunk.get("chunk_id", "").startswith("ECOM_2020")
]

print("E-Commerce chunks:", len(selected))

for chunk in selected[:3]:
    print("\n" + "-" * 70)
    print(json.dumps(chunk, indent=2, ensure_ascii=False))

print("\n" + "=" * 70)
print("METADATA INSPECTION COMPLETE")
