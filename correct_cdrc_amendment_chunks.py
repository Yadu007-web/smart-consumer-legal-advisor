from pathlib import Path
import json
import shutil

FILE = Path(
    "data/knowledge_base/chunks/cdrc_amendment_chunks.json"
)

BACKUP = FILE.with_name(
    "cdrc_amendment_chunks_pre_correction_backup.json"
)

if not FILE.exists():
    raise FileNotFoundError(FILE)

if not BACKUP.exists():
    shutil.copy2(FILE, BACKUP)
    print("Backup created:", BACKUP)

chunks = json.loads(FILE.read_text(encoding="utf-8"))

by_id = {c["chunk_id"]: c for c in chunks}

# --------------------------------------------------
# 1. Clean 2022 District fee chunk
# --------------------------------------------------

district = by_id["CDRC_AMENDMENT_2022_FEE_DISTRICT"]

district["text"] = district["text"].replace(
    " District Commission TABLE. District Commission.",
    " District Commission."
)

district["text"] = district["text"].removesuffix(
    " State Commission"
).strip()

# --------------------------------------------------
# 2. Clean 2022 State fee chunk
# --------------------------------------------------

state = by_id["CDRC_AMENDMENT_2022_FEE_STATE"]

state["text"] = state["text"].removesuffix(
    " National Commission"
).strip()

# --------------------------------------------------
# 3. Remove remaining 2023 Gazette page artefact
# --------------------------------------------------

national_2023 = by_id[
    "CDRC_AMENDMENT_2023_FEE_R06_R11"
]

national_2023["text"] = national_2023["text"].replace(
    "[भाग II—खण् ड 3(i)]",
    " "
)

# --------------------------------------------------
# 4. Correct 2023 preamble source pages
# --------------------------------------------------

preamble_2023 = by_id["CDRC_AMENDMENT_2023_PREAMBLE"]

preamble_2023["source_pages"] = {
    "start_page": 2,
    "end_page": 2
}

# --------------------------------------------------
# 5. Recalculate token counts
# --------------------------------------------------

from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

for chunk in chunks:
    text = chunk["text"].strip()
    chunk["text"] = text

    chunk["token_count"] = len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    )

# --------------------------------------------------
# 6. Validate
# --------------------------------------------------

assert len(chunks) == 7
assert len({c["chunk_id"] for c in chunks}) == 7

assert "TABLE. District Commission." not in district["text"]
assert "State Commission" not in district["text"]

assert "National Commission" not in state["text"]

assert "भाग II" not in national_2023["text"]

assert preamble_2023["source_pages"]["start_page"] == 2

assert all(c["token_count"] <= 240 for c in chunks)

FILE.write_text(
    json.dumps(chunks, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("AMENDMENT CHUNK CORRECTION")
print("=" * 70)

for chunk in chunks:
    print(
        f"{chunk['chunk_id']:<42}"
        f"{chunk['token_count']:>4} tokens"
    )

print("\nDistrict heading duplication: FIXED")
print("Unnecessary Commission labels: REMOVED")
print("2023 Gazette artefact: REMOVED")
print("2023 preamble page metadata: CORRECTED")
print("Token counts: UPDATED")
print("\nCORRECTION COMPLETE")