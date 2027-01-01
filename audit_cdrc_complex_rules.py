import json
from pathlib import Path

file = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_chunks_refined.json"
)

records = json.loads(file.read_text(encoding="utf-8"))

target_rules = {9, 10, 11, 12, 14}

for number in sorted(target_rules):
    selected = [
        r for r in records
        if r["rule_number"] == number
        and r.get("chunk_type") == "consumer_commission_rule"
    ]

    print("\n" + "=" * 85)
    print(f"RULE {number} — {len(selected)} CHUNKS")
    print("=" * 85)

    for record in selected:
        print("\n" + "-" * 75)
        print(record["chunk_id"], "|", record["token_count"], "tokens")
        print("-" * 75)
        print(record["text"])

print("\nCOMPLEX RULE CONTENT AUDIT COMPLETE")
