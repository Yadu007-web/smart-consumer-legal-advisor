from pathlib import Path
import json

BASE = Path("data/knowledge_base/chunks")

ORIGINAL_FILE = BASE / "cdrc_rules_2020_chunks_refined.json"
AMENDMENT_FILE = BASE / "cdrc_amendment_chunks.json"

OUTPUT_FILE = BASE / "cdrc_rules_2020_with_amendments_chunks.json"

# --------------------------------------------------
# Load source collections
# --------------------------------------------------

for file in [ORIGINAL_FILE, AMENDMENT_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"Missing source file: {file}")

original = json.loads(
    ORIGINAL_FILE.read_text(encoding="utf-8")
)

amendments = json.loads(
    AMENDMENT_FILE.read_text(encoding="utf-8")
)

if not isinstance(original, list) or not isinstance(amendments, list):
    raise TypeError("Both source files must contain JSON lists.")

print("=" * 75)
print("CDRC COLLECTION COMBINATION")
print("=" * 75)

print("Original rules chunks:", len(original))
print("Amendment chunks:", len(amendments))

# --------------------------------------------------
# Verify source counts
# --------------------------------------------------

assert len(original) == 56, "Unexpected original chunk count"
assert len(amendments) == 7, "Unexpected amendment chunk count"

# --------------------------------------------------
# Combine without modifying source objects
# --------------------------------------------------

combined = original + amendments

# --------------------------------------------------
# Structural validation
# --------------------------------------------------

ids = [c.get("chunk_id") for c in combined]

assert all(ids), "Missing chunk ID detected"
assert len(ids) == len(set(ids)), "Duplicate chunk IDs detected"

assert len(combined) == 63

assert all(
    isinstance(c.get("text"), str) and c["text"].strip()
    for c in combined
), "Empty or invalid chunk text detected"

assert all(
    isinstance(c.get("token_count"), int)
    and c["token_count"] <= 240
    for c in combined
), "Invalid token count or chunk exceeding 240 tokens"

# --------------------------------------------------
# Check amendment representation
# --------------------------------------------------

years = {
    year: sum(
        1 for c in combined
        if c.get("amendment_year") == year
    )
    for year in [2022, 2023]
}

assert years[2022] == 4
assert years[2023] == 3

# --------------------------------------------------
# Report metadata schema differences
# --------------------------------------------------

original_keys = set().union(
    *(set(c.keys()) for c in original)
)

amendment_keys = set().union(
    *(set(c.keys()) for c in amendments)
)

print("\nOriginal-only metadata fields:")
print(sorted(original_keys - amendment_keys))

print("\nAmendment-only metadata fields:")
print(sorted(amendment_keys - original_keys))

# --------------------------------------------------
# Save combined collection
# --------------------------------------------------

OUTPUT_FILE.write_text(
    json.dumps(combined, indent=2, ensure_ascii=False),
    encoding="utf-8"
)

# --------------------------------------------------
# Final checks
# --------------------------------------------------

saved = json.loads(
    OUTPUT_FILE.read_text(encoding="utf-8")
)

assert len(saved) == 63
assert [c["chunk_id"] for c in saved] == ids

print("\n" + "=" * 75)
print("COMBINED COLLECTION VALIDATION")
print("=" * 75)

print("Original rules chunks: PASS (56)")
print("2022 amendment chunks: PASS (4)")
print("2023 amendment chunks: PASS (3)")
print("Total chunks: PASS (63)")
print("Unique IDs: PASS")
print("Non-empty text: PASS")
print("Token limit: PASS")
print("Saved file integrity: PASS")

print("\nOutput:", OUTPUT_FILE)
print("\nCDRC COMBINED COLLECTION CREATED")