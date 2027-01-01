import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

files = [
    ROOT / "data/knowledge_base/chunks/all_legal_chunks_rule_8_integrated.json",
]

for file in files:
    print("\n" + "=" * 70)
    print("FILE:", file.name)
    print("=" * 70)

    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Top-level type:", type(data).__name__)

    if isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))

        chunks = data.get("chunks", [])
    elif isinstance(data, list):
        chunks = data
    else:
        chunks = []

    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks[:3], start=1):
        print(f"\nSAMPLE CHUNK {i}")
        print(json.dumps(chunk, indent=2, ensure_ascii=False)[:2500])

    print("\nLAST CHUNK ID:")
    if chunks:
        print(chunks[-1].get("chunk_id", "No chunk_id field"))

print("\n" + "=" * 70)
print("KNOWLEDGE-BASE STRUCTURE INSPECTION COMPLETE")
