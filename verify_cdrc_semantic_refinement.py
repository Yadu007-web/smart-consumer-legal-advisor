import json
import re
from pathlib import Path

base = Path("data/knowledge_base/chunks")

backup = json.loads(
    (base / "cdrc_rules_2020_chunks_pre_semantic_refinement_backup.json")
    .read_text(encoding="utf-8")
)

current = json.loads(
    (base / "cdrc_rules_2020_chunks_refined.json")
    .read_text(encoding="utf-8")
)

old = {r["chunk_id"]: r for r in backup}
new = {r["chunk_id"]: r for r in current}

print("=" * 75)
print("CDRC SEMANTIC REFINEMENT CONTENT VERIFICATION")
print("=" * 75)

print("\n1. STANDALONE NUMERIC LINES REMOVED")

removed_numbers = []

for cid, record in old.items():
    if cid not in new:
        continue

    old_lines = record["text"].splitlines()
    new_text = new[cid]["text"]

    for line in old_lines:
        stripped = line.strip()

        if (
            re.fullmatch(r"\d{1,3}", stripped)
            and stripped not in new_text.split()
        ):
            removed_numbers.append((cid, stripped))

if removed_numbers:
    for cid, number in removed_numbers:
        print(f"{cid}: removed standalone number '{number}'")
else:
    print("No standalone numeric lines detected as removed.")

print("\n2. MERGED RULE 9")
for cid in ["CDRC_2020_R009_C01"]:
    print(new[cid]["text"])

print("\n3. MERGED RULE 10")
print(new["CDRC_2020_R010_C01"]["text"])

print("\n4. MERGED RULE 11")
print(new["CDRC_2020_R011_C06"]["text"])

print("\n5. MERGED RULE 14")
print(new["CDRC_2020_R014_C06"]["text"])

print("\n6. RULE 12 HEADER CHECK")
for r in current:
    if r.get("rule_number") == 12:
        print(r["chunk_id"], "|", r["token_count"], "tokens")
        print("Hindi Gazette header:", "[भाग" in r["text"])
        print("English Gazette header:", "THE GAZETTE OF INDIA" in r["text"])

print("\n7. FINAL COUNTS")
print("Chunks:", len(current))
print("Unique IDs:", len(new) == len(current))
print("Largest chunk:", max(r["token_count"] for r in current))

print("\nCONTENT VERIFICATION COMPLETE")
