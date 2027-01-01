import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FILE = (
    ROOT / "data" / "knowledge_base" / "chunks"
    / "cdrc_rules_2020_chunks.json"
)

records = json.loads(FILE.read_text(encoding="utf-8"))

print("=" * 90)
print("CDRC RULE 7 AND SCHEDULE I CHUNK INSPECTION")
print("=" * 90)

for record in records:
    chunk_id = record["chunk_id"]

    if (
        record.get("rule_number") == 7
        or record.get("schedule") == "Schedule I"
    ):
        print("\n" + "-" * 90)
        print(chunk_id)
        print("Tokens:", record["token_count"])
        print("-" * 90)
        print(record["text"])

print("\n" + "=" * 90)
print("INSPECTION COMPLETE")
print("=" * 90)
