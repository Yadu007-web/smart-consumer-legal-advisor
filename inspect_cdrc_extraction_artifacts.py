import json
from pathlib import Path

base = Path("data/knowledge_base/chunks")

backup = json.loads(
    (base / "cdrc_rules_2020_chunks_pre_semantic_refinement_backup.json")
    .read_text(encoding="utf-8")
)

records = {r["chunk_id"]: r for r in backup}

raw_file = Path(
    "data/processed/legal_documents/"
    "consumer_commission_rules_2020_raw.txt"
)

raw = raw_file.read_text(encoding="utf-8")

print("=" * 75)
print("ORIGINAL SOURCE VERIFICATION")
print("=" * 75)

print("\n1. RULE 2 DEFINITION (g)")
text = records["CDRC_2020_R002_DG_G"]["text"]
print(text)

print("\n2. RULE 10 PAGE BREAK")
text = (
    records["CDRC_2020_R010_C01"]["text"]
    + "\n"
    + records["CDRC_2020_R010_C02"]["text"]
)
print(text)

print("\n3. RULE 14(3)")
print(records["CDRC_2020_R014_C03"]["text"])

print("\n4. ORIGINAL RAW SOURCE — MATCHING CONTEXTS")

for term in [
    "Credit of amount payable",
    "Memorandum shall be accompanied by a crossed Demand Draft",
    "conveniently"
]:
    position = raw.find(term)

    if position >= 0:
        print("\n---", term, "---")
        print(raw[max(0, position - 250):position + 1100])
    else:
        print("\nTerm not found:", term)

print("\nSOURCE INSPECTION COMPLETE")
