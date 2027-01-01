from pathlib import Path
import json
import shutil

FILE = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

BACKUP = FILE.with_name(
    "cdrc_rules_2020_with_amendments_metadata_backup.json"
)

if not FILE.exists():
    raise FileNotFoundError(FILE)

if not BACKUP.exists():
    shutil.copy2(FILE, BACKUP)
    print("Backup created:", BACKUP)

chunks = json.loads(FILE.read_text(encoding="utf-8"))

PRINCIPAL_DOCUMENT = (
    "Consumer Protection "
    "(Consumer Disputes Redressal Commissions) Rules, 2020"
)

# --------------------------------------------------
# Preserve original legal text and token counts
# --------------------------------------------------

original_text = {
    c["chunk_id"]: c["text"]
    for c in chunks
}

original_tokens = {
    c["chunk_id"]: c["token_count"]
    for c in chunks
}

# --------------------------------------------------
# Normalize metadata
# --------------------------------------------------

for chunk in chunks:

    chunk["source_document"] = PRINCIPAL_DOCUMENT

    if chunk.get("amendment_year") in [2022, 2023]:

        chunk["amends_document"] = PRINCIPAL_DOCUMENT

    if chunk.get("amendment_year") == 2023:

        chunk["amendment_title"] = (
            "Consumer Protection "
            "(Consumer Disputes Redressal Commissions) "
            "(Amendment) Rules, 2023"
        )

# --------------------------------------------------
# Validate
# --------------------------------------------------

assert len(chunks) == 63

assert all(
    c["source_document"] == PRINCIPAL_DOCUMENT
    for c in chunks
)

amendment_chunks = [
    c for c in chunks
    if c.get("amendment_year") in [2022, 2023]
]

assert len(amendment_chunks) == 7

assert all(
    c.get("amends_document") == PRINCIPAL_DOCUMENT
    for c in amendment_chunks
)

chunk_2023 = [
    c for c in amendment_chunks
    if c.get("amendment_year") == 2023
]

assert all(
    c["amendment_title"] ==
    "Consumer Protection "
    "(Consumer Disputes Redressal Commissions) "
    "(Amendment) Rules, 2023"
    for c in chunk_2023
)

# Ensure legal text and token counts remain unchanged
assert all(
    c["text"] == original_text[c["chunk_id"]]
    for c in chunks
)

assert all(
    c["token_count"] == original_tokens[c["chunk_id"]]
    for c in chunks
)

# --------------------------------------------------
# Save
# --------------------------------------------------

FILE.write_text(
    json.dumps(chunks, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

print("\n" + "=" * 70)
print("CDRC METADATA NORMALIZATION")
print("=" * 70)

print("Total chunks:", len(chunks))
print("Standardized source_document: PASS")
print("amends_document added: PASS")
print("2023 amendment title corrected: PASS")
print("Legal text unchanged: PASS")
print("Token counts unchanged: PASS")

print("\nMETADATA NORMALIZATION COMPLETE")