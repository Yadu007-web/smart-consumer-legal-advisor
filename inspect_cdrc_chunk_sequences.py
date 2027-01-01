import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FILES = [
    ROOT / "data/knowledge_base/chunks/cdrc_rules_2020_chunks_refined.json",
    ROOT / "data/knowledge_base/chunks/cdrc_rules_2020_with_amendments_chunks.json",
    ROOT / "data/knowledge_base/chunks/all_legal_chunks_rule_8_cdrc_integrated.json",
]

TARGET_RULES = {"9", "10", "11", "14"}

for path in FILES:
    print("\n" + "=" * 90)
    print(path.name)
    print("=" * 90)

    with path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)

    for rule in sorted(TARGET_RULES, key=int):
        selected = [
            (index, chunk)
            for index, chunk in enumerate(chunks)
            if chunk.get("chunk_type") == "rule"
            and chunk.get("chunk_id", "").startswith(
                f"CDRC_2020_R{int(rule):03d}_"
            )
        ]

        if not selected:
            continue

        print(f"\nRULE {rule}")
        print("-" * 90)

        for index, chunk in selected:
            print(f"Collection position : {index}")
            print(f"Chunk ID            : {chunk.get('chunk_id')}")
            print(f"Sequence            : {chunk.get('chunk_sequence')}")
            print(f"Declared total      : {chunk.get('chunk_total')}")
            print(f"Token count         : {chunk.get('token_count')}")
            print(f"Text                : {chunk.get('text', '')[:350]}")
            print()