import json
from pathlib import Path
from collections import Counter

MASTER = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_integrated.json"
)

CDRC = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

INTEGRATED = Path(
    "data/knowledge_base/chunks/"
    "all_legal_chunks_rule_8_cdrc_integrated.json"
)


def load(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


master = load(MASTER)
cdrc = load(CDRC)
integrated = load(INTEGRATED)

print("=" * 85)
print("INTEGRATED KB METADATA SCHEMA INSPECTION")
print("=" * 85)

# --------------------------------------------------
# 1. Compare field distributions
# --------------------------------------------------

for name, chunks in [
    ("ORIGINAL MASTER", master),
    ("CDRC COLLECTION", cdrc),
    ("INTEGRATED COLLECTION", integrated),
]:
    print(f"\n{name}")
    print("-" * 85)
    print("Chunks:", len(chunks))

    field_counts = Counter()

    for chunk in chunks:
        field_counts.update(chunk.keys())

    for field, count in sorted(field_counts.items()):
        print(f"{field:<35} {count}/{len(chunks)}")


# --------------------------------------------------
# 2. Inspect representative original master chunks
# --------------------------------------------------

print("\n" + "=" * 85)
print("ORIGINAL MASTER SAMPLE CHUNKS")
print("=" * 85)

for index in [0, 1, 2, 10, 50, 100, 200]:
    if index >= len(master):
        continue

    chunk = master[index]

    print(f"\nMASTER CHUNK INDEX: {index}")
    print("-" * 85)

    print("Chunk ID:", chunk.get("chunk_id"))
    print("Available fields:", sorted(chunk.keys()))

    for key, value in chunk.items():
        if key == "text":
            print("text:", repr(str(value)[:180]))
        else:
            print(f"{key}: {repr(value)[:250]}")


# --------------------------------------------------
# 3. Inspect representative CDRC chunks
# --------------------------------------------------

print("\n" + "=" * 85)
print("CDRC SAMPLE CHUNKS")
print("=" * 85)

for index in [0, 1, 5, 55, 56, 59, 62]:
    if index >= len(cdrc):
        continue

    chunk = cdrc[index]

    print(f"\nCDRC CHUNK INDEX: {index}")
    print("-" * 85)

    for key, value in chunk.items():
        if key == "text":
            print("text:", repr(str(value)[:180]))
        else:
            print(f"{key}: {repr(value)[:250]}")


# --------------------------------------------------
# 4. Check token-related fields in original master
# --------------------------------------------------

print("\n" + "=" * 85)
print("TOKEN-RELATED FIELD INSPECTION")
print("=" * 85)

for name, chunks in [
    ("MASTER", master),
    ("CDRC", cdrc),
]:
    print(f"\n{name}")

    possible_fields = sorted({
        key
        for chunk in chunks
        for key in chunk.keys()
        if any(
            term in key.lower()
            for term in ["token", "length", "count", "word"]
        )
    })

    print("Possible token-related fields:", possible_fields)

    for field in possible_fields:
        values = [
            chunk.get(field)
            for chunk in chunks
            if field in chunk
        ]

        print(f"\n{field}")
        print("Present:", len(values))
        print("Sample values:", values[:10])


# --------------------------------------------------
# 5. Confirm integrated collection is preserved
# --------------------------------------------------

print("\n" + "=" * 85)
print("INTEGRATION PRESERVATION CHECK")
print("=" * 85)

print(
    "Master preserved:",
    integrated[:len(master)] == master
)

print(
    "CDRC appended:",
    integrated[len(master):] == cdrc
)

print(
    "Total integrated chunks:",
    len(integrated)
)

print("\nSCHEMA INSPECTION COMPLETE")