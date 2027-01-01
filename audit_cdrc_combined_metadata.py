from pathlib import Path
from collections import Counter
import json

FILE = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

chunks = json.loads(FILE.read_text(encoding="utf-8"))

print("=" * 75)
print("CDRC COMBINED METADATA COMPATIBILITY AUDIT")
print("=" * 75)

print("\nTotal chunks:", len(chunks))

# --------------------------------------------------
# 1. Metadata key distribution
# --------------------------------------------------

key_counts = Counter()

for chunk in chunks:
    key_counts.update(chunk.keys())

print("\n1. METADATA FIELD COVERAGE")
print("-" * 75)

for key, count in sorted(key_counts.items()):
    print(f"{key:<30} {count:>3}/63")

# --------------------------------------------------
# 2. Important common fields
# --------------------------------------------------

important_fields = [
    "chunk_id",
    "text",
    "token_count",
    "chunk_type",
    "source_document",
    "source_version",
    "source_pages",
    "rule_number",
    "rule_title",
]

print("\n2. COMMON FIELD COVERAGE")
print("-" * 75)

for field in important_fields:
    count = sum(
        1 for c in chunks
        if field in c and c[field] is not None
    )

    print(f"{field:<25} {count}/63")

# --------------------------------------------------
# 3. Chunk type distribution
# --------------------------------------------------

print("\n3. CHUNK TYPE DISTRIBUTION")
print("-" * 75)

types = Counter(
    c.get("chunk_type", "MISSING")
    for c in chunks
)

for name, count in types.items():
    print(f"{name:<40} {count}")

# --------------------------------------------------
# 4. Source version distribution
# --------------------------------------------------

print("\n4. SOURCE VERSION DISTRIBUTION")
print("-" * 75)

versions = Counter(
    c.get("source_version", "MISSING")
    for c in chunks
)

for name, count in versions.items():
    print(f"{name:<40} {count}")

# --------------------------------------------------
# 5. Source document distribution
# --------------------------------------------------

print("\n5. SOURCE DOCUMENT DISTRIBUTION")
print("-" * 75)

sources = Counter(
    c.get("source_document", "MISSING")
    for c in chunks
)

for name, count in sources.items():
    print(f"{name:<40} {count}")

# --------------------------------------------------
# 6. Field type consistency
# --------------------------------------------------

print("\n6. FIELD TYPE CONSISTENCY")
print("-" * 75)

for field in important_fields:
    observed_types = Counter(
        type(c[field]).__name__
        for c in chunks
        if field in c and c[field] is not None
    )

    print(f"{field:<25} {dict(observed_types)}")

# --------------------------------------------------
# 7. Representative records
# --------------------------------------------------

print("\n7. REPRESENTATIVE ORIGINAL RULE CHUNK")
print("-" * 75)

print(json.dumps(chunks[0], indent=2, ensure_ascii=False))

print("\n8. REPRESENTATIVE 2022 AMENDMENT CHUNK")
print("-" * 75)

record_2022 = next(
    c for c in chunks
    if c.get("amendment_year") == 2022
    and c.get("chunk_type") == "legal_amendment"
)

print(json.dumps(record_2022, indent=2, ensure_ascii=False))

print("\n9. REPRESENTATIVE 2023 AMENDMENT CHUNK")
print("-" * 75)

record_2023 = next(
    c for c in chunks
    if c.get("amendment_year") == 2023
    and c.get("chunk_type") == "legal_amendment"
)

print(json.dumps(record_2023, indent=2, ensure_ascii=False))

print("\n" + "=" * 75)
print("METADATA COMPATIBILITY AUDIT COMPLETE")
print("=" * 75)
