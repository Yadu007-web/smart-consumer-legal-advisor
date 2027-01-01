from pathlib import Path
from collections import Counter
import json
import sys

# ============================================================
# CONFIGURATION
# ============================================================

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

TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"

EXPECTED_MASTER = 228
EXPECTED_CDRC = 63
EXPECTED_TOTAL = 291

CDRC_TITLE = (
    "Consumer Protection "
    "(Consumer Disputes Redressal Commissions) Rules, 2020"
)

results = []


def load_json(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def check(name, condition, detail=""):
    passed = bool(condition)
    results.append((name, passed))

    print(
        f"{name}: {'PASS' if passed else 'FAIL'}"
        + (f" | {detail}" if detail else "")
    )


def validate_page_range(value, start_key, end_key):
    if not isinstance(value, dict):
        return False

    start = value.get(start_key)
    end = value.get(end_key)

    return (
        isinstance(start, int)
        and not isinstance(start, bool)
        and isinstance(end, int)
        and not isinstance(end, bool)
        and start > 0
        and end >= start
    )


def validate_master_page_range(value):
    """
    Accept either valid page-range schema used by the
    original master collection:

    1. {"start": 6, "end": 6}
    2. {"start_page": 8, "end_page": 9}
    """

    return (
        validate_page_range(value, "start", "end")
        or validate_page_range(value, "start_page", "end_page")
    )


# ============================================================
# 1. LOAD COLLECTIONS
# ============================================================

print("=" * 85)
print("CORRECTED FULL INTEGRATED KNOWLEDGE BASE AUDIT")
print("=" * 85)

for path in [MASTER, CDRC, INTEGRATED]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

master = load_json(MASTER)
cdrc = load_json(CDRC)
integrated = load_json(INTEGRATED)

check(
    "All collections are JSON lists",
    all(isinstance(x, list) for x in [master, cdrc, integrated])
)

if not all(isinstance(x, list) for x in [master, cdrc, integrated]):
    raise TypeError("Invalid collection structure.")

print("\nCOLLECTION COUNTS")
print("-" * 85)
print("Original master:", len(master))
print("CDRC:", len(cdrc))
print("Integrated:", len(integrated))


# ============================================================
# 2. COLLECTION PRESERVATION
# ============================================================

print("\n" + "=" * 85)
print("COLLECTION PRESERVATION")
print("=" * 85)

check("Original master has 228 chunks", len(master) == EXPECTED_MASTER)
check("CDRC collection has 63 chunks", len(cdrc) == EXPECTED_CDRC)
check("Integrated collection has 291 chunks", len(integrated) == EXPECTED_TOTAL)

check(
    "Original master preserved exactly",
    integrated[:len(master)] == master
)

check(
    "CDRC chunks appended exactly",
    integrated[len(master):] == cdrc
)

check(
    "Integrated collection equals master + CDRC",
    integrated == master + cdrc
)


# ============================================================
# 3. CHUNK ID AND TEXT VALIDATION
# ============================================================

print("\n" + "=" * 85)
print("CHUNK ID AND TEXT VALIDATION")
print("=" * 85)

ids = [c.get("chunk_id") for c in integrated]

check(
    "Every chunk has a non-empty string ID",
    all(isinstance(x, str) and x.strip() for x in ids)
)

check(
    "All 291 chunk IDs are unique",
    len(ids) == len(set(ids))
)

check(
    "No cross-collection ID collisions",
    not (
        {c.get("chunk_id") for c in master}
        & {c.get("chunk_id") for c in cdrc}
    )
)

check(
    "Every chunk has non-empty legal text",
    all(
        isinstance(c.get("text"), str) and c["text"].strip()
        for c in integrated
    )
)


# ============================================================
# 4. COMMON METADATA VALIDATION
# ============================================================

print("\n" + "=" * 85)
print("COMMON METADATA VALIDATION")
print("=" * 85)

common_fields = [
    "chunk_id",
    "text",
    "chunk_type",
    "source_document",
    "source_version",
    "source_pages",
]

missing_common = []

for index, chunk in enumerate(integrated):
    for field in common_fields:
        if field not in chunk:
            missing_common.append((index, field))

check(
    "Common metadata fields exist in all chunks",
    not missing_common,
    f"Missing entries: {len(missing_common)}"
)

check(
    "Common metadata string fields have valid types",
    all(
        isinstance(c.get(field), str) and c[field].strip()
        for c in integrated
        for field in [
            "chunk_id",
            "text",
            "chunk_type",
            "source_document",
            "source_version",
        ]
    )
)


# ============================================================
# 5. ORIGINAL MASTER SCHEMA VALIDATION
# ============================================================

print("\n" + "=" * 85)
print("ORIGINAL MASTER SCHEMA VALIDATION")
print("=" * 85)

master_schema_valid = True
master_page_ranges_valid = True

for chunk in master:

    if not isinstance(chunk.get("source_document"), str):
        master_schema_valid = False

    if not isinstance(chunk.get("source_version"), str):
        master_schema_valid = False

    if not isinstance(chunk.get("chunk_type"), str):
        master_schema_valid = False

    # Accept both legitimate page-range formats.
    if not validate_master_page_range(chunk.get("source_pages")):
        master_page_ranges_valid = False

    # Validate optional section metadata when present.
    if "section_number" in chunk:
        if not isinstance(chunk["section_number"], int):
            master_schema_valid = False

    if "section_title" in chunk:
        if not isinstance(chunk["section_title"], str):
            master_schema_valid = False

    if "chapter" in chunk:
        if not isinstance(chunk["chapter"], str):
            master_schema_valid = False

    if "chapter_title" in chunk:
        if not isinstance(chunk["chapter_title"], str):
            master_schema_valid = False

    if "footnote_ids" in chunk:
        if not isinstance(chunk["footnote_ids"], list):
            master_schema_valid = False

    if "footnotes" in chunk:
        if not isinstance(chunk["footnotes"], list):
            master_schema_valid = False

check(
    "Original master metadata types are valid",
    master_schema_valid
)

check(
    "Original master page ranges use valid supported formats",
    master_page_ranges_valid
)

check(
    "Original master has no artificial token_count requirement",
    all("token_count" not in c for c in master)
)


# ============================================================
# 6. CDRC SCHEMA VALIDATION
# ============================================================

print("\n" + "=" * 85)
print("CDRC SCHEMA VALIDATION")
print("=" * 85)

cdrc_required_fields = [
    "chunk_id",
    "text",
    "token_count",
    "chunk_type",
    "source_document",
    "source_version",
    "source_pages",
    "rule_number",
    "rule_title",
    "notification_date",
    "notification_number",
]

cdrc_missing = []

for chunk in cdrc:
    for field in cdrc_required_fields:
        if field not in chunk:
            cdrc_missing.append((chunk.get("chunk_id"), field))

check(
    "All CDRC required metadata fields exist",
    not cdrc_missing,
    f"Missing entries: {len(cdrc_missing)}"
)

cdrc_types_valid = True
cdrc_pages_valid = True

for chunk in cdrc:

    if not isinstance(chunk.get("token_count"), int):
        cdrc_types_valid = False

    if isinstance(chunk.get("token_count"), bool):
        cdrc_types_valid = False

    if not isinstance(chunk.get("rule_number"), int):
        cdrc_types_valid = False

    if not isinstance(chunk.get("rule_title"), str):
        cdrc_types_valid = False

    if not isinstance(chunk.get("notification_date"), str):
        cdrc_types_valid = False

    if not isinstance(chunk.get("notification_number"), str):
        cdrc_types_valid = False

    if not validate_page_range(
        chunk.get("source_pages"), "start_page", "end_page"
    ):
        cdrc_pages_valid = False

check(
    "CDRC metadata data types are valid",
    cdrc_types_valid
)

check(
    "CDRC source page ranges are valid",
    cdrc_pages_valid
)

check(
    "CDRC token counts are positive and at most 240",
    all(
        isinstance(c.get("token_count"), int)
        and not isinstance(c.get("token_count"), bool)
        and 0 < c["token_count"] <= 240
        for c in cdrc
    )
)


# ============================================================
# 7. TOKENIZER VERIFICATION
# ============================================================

print("\n" + "=" * 85)
print("CDRC TOKENIZER VERIFICATION")
print("=" * 85)

try:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)

    mismatches = []

    for chunk in cdrc:
        actual = len(
            tokenizer.encode(
                chunk["text"],
                add_special_tokens=True
            )
        )

        if actual != chunk["token_count"]:
            mismatches.append({
                "chunk_id": chunk["chunk_id"],
                "stored": chunk["token_count"],
                "actual": actual,
            })

    check(
        "CDRC stored token counts match MiniLM including special tokens",
        not mismatches,
        f"Mismatches: {len(mismatches)}"
    )

    if mismatches:
        print("\nToken count mismatches:")

        for item in mismatches[:20]:
            print(item)

except Exception as exc:
    check(
        "CDRC stored token counts match MiniLM including special tokens",
        False,
        f"Tokenizer error: {exc}"
    )


# ============================================================
# 8. SOURCE DISTRIBUTION
# ============================================================

print("\n" + "=" * 85)
print("SOURCE DISTRIBUTION")
print("=" * 85)

source_counts = Counter(
    c.get("source_document")
    for c in integrated
)

for source, count in source_counts.items():
    print(f"{source}: {count}")

check(
    "All CDRC chunks use standardized source title",
    sum(
        1 for c in cdrc
        if c.get("source_document") == CDRC_TITLE
    ) == EXPECTED_CDRC
)

version_counts = Counter(
    c.get("source_version")
    for c in cdrc
)

print("\nCDRC version distribution:")

for version, count in version_counts.items():
    print(f"{version}: {count}")

check(
    "CDRC source-version distribution is correct",
    version_counts == Counter({
        "Original Rules, 2020": 56,
        "2022 Amendment": 4,
        "2023 Amendment": 3,
    })
)


# ============================================================
# 9. CDRC CHUNK TYPE DISTRIBUTION
# ============================================================

print("\n" + "=" * 85)
print("CDRC CHUNK TYPE DISTRIBUTION")
print("=" * 85)

type_counts = Counter(c.get("chunk_type") for c in cdrc)

for chunk_type, count in type_counts.items():
    print(f"{chunk_type}: {count}")

expected_types = Counter({
    "consumer_commission_rule": 49,
    "consumer_commission_fee_table": 3,
    "consumer_commission_schedule": 4,
    "legal_amendment": 2,
    "consumer_commission_fee_amendment": 5,
})

check(
    "CDRC chunk type distribution is correct",
    type_counts == expected_types
)


# ============================================================
# 10. RULE AND SCHEDULE COVERAGE
# ============================================================

print("\n" + "=" * 85)
print("CDRC RULE AND SCHEDULE COVERAGE")
print("=" * 85)

original_rules = [
    c for c in cdrc
    if c.get("source_version") == "Original Rules, 2020"
    and c.get("chunk_type") == "consumer_commission_rule"
]

represented_rules = {
    c.get("rule_number")
    for c in original_rules
}

expected_rules = set(range(1, 19))

missing_rules = sorted(expected_rules - represented_rules)

check(
    "All 18 original Rules are represented",
    represented_rules == expected_rules,
    f"Missing rules: {missing_rules}"
)

schedule_chunks = [
    c for c in cdrc
    if c.get("chunk_type") == "consumer_commission_schedule"
]

schedule_sections = {
    c.get("schedule_section")
    for c in schedule_chunks
}

check(
    "All four Schedule I sections are represented",
    schedule_sections == {1, 2, 3, 4},
    f"Found: {sorted(str(x) for x in schedule_sections)}"
)

original_fee_tables = [
    c for c in cdrc
    if c.get("chunk_type") == "consumer_commission_fee_table"
]

check(
    "Original 2020 fee table has three chunks",
    len(original_fee_tables) == 3
)


# ============================================================
# 11. AMENDMENT CHRONOLOGY
# ============================================================

print("\n" + "=" * 85)
print("AMENDMENT CHRONOLOGY")
print("=" * 85)

amendment_2022 = [
    c for c in cdrc
    if c.get("amendment_year") == 2022
]

amendment_2023 = [
    c for c in cdrc
    if c.get("amendment_year") == 2023
]

check(
    "Four 2022 amendment chunks retained",
    len(amendment_2022) == 4
)

check(
    "Three 2023 amendment chunks retained",
    len(amendment_2023) == 3
)

check(
    "2022 notification number is G.S.R. 892(E)",
    all(
        c.get("notification_number") == "G.S.R. 892(E)"
        for c in amendment_2022
    )
)

check(
    "2023 notification number is G.S.R. 606(E)",
    all(
        c.get("notification_number") == "G.S.R. 606(E)"
        for c in amendment_2023
    )
)

check(
    "2022 effective date is 21 December 2022",
    all(
        c.get("effective_date") == "21 December 2022"
        for c in amendment_2022
    )
)

check(
    "2023 effective date is 17 August 2023",
    all(
        c.get("effective_date") == "17 August 2023"
        for c in amendment_2023
    )
)


# ============================================================
# 12. SUPERSESSION VALIDATION
# ============================================================

print("\n" + "=" * 85)
print("SUPERSESSION VALIDATION")
print("=" * 85)

id_map = {
    c["chunk_id"]: c
    for c in cdrc
}

references_valid = True
reference_count = 0

for chunk in cdrc:

    for field in ["supersedes", "superseded_by"]:

        refs = chunk.get(field, [])

        if not isinstance(refs, list):
            references_valid = False
            continue

        for ref in refs:
            reference_count += 1

            if ref not in id_map:
                references_valid = False

check(
    "All supersession references exist",
    references_valid,
    f"References checked: {reference_count}"
)

original_fee = [
    c for c in cdrc
    if c.get("chunk_type") == "consumer_commission_fee_table"
]

fee_2022 = [
    c for c in amendment_2022
    if c.get("chunk_type") == "consumer_commission_fee_amendment"
]

fee_2023 = [
    c for c in amendment_2023
    if c.get("chunk_type") == "consumer_commission_fee_amendment"
]

original_fee_ids = {c["chunk_id"] for c in original_fee}
fee_2022_ids = {c["chunk_id"] for c in fee_2022}
fee_2023_ids = {c["chunk_id"] for c in fee_2023}

check(
    "Three original fee chunks are historical",
    len(original_fee) == 3
    and all(
        c.get("version_status") == "historical_superseded"
        for c in original_fee
    )
)

check(
    "Three 2022 fee chunks are historical",
    len(fee_2022) == 3
    and all(
        c.get("version_status") == "historical_superseded"
        for c in fee_2022
    )
)

check(
    "Two 2023 fee chunks are latest in collection",
    len(fee_2023) == 2
    and all(
        c.get("version_status") == "latest_in_collection"
        for c in fee_2023
    )
)

check(
    "Original fee chunks link to 2022",
    all(
        set(c.get("superseded_by", [])) == fee_2022_ids
        for c in original_fee
    )
)

check(
    "2022 fee chunks link back to original",
    all(
        set(c.get("supersedes", [])) == original_fee_ids
        for c in fee_2022
    )
)

check(
    "2022 fee chunks link forward to 2023",
    all(
        set(c.get("superseded_by", [])) == fee_2023_ids
        for c in fee_2022
    )
)

check(
    "2023 fee chunks link back to 2022",
    all(
        set(c.get("supersedes", [])) == fee_2022_ids
        for c in fee_2023
    )
)


# ============================================================
# 13. FINAL INTEGRITY
# ============================================================

print("\n" + "=" * 85)
print("FINAL INTEGRITY")
print("=" * 85)

check(
    "No integrated chunk has empty text",
    all(
        isinstance(c.get("text"), str) and c["text"].strip()
        for c in integrated
    )
)

check(
    "No CDRC chunk exceeds 240 stored tokens",
    all(
        isinstance(c.get("token_count"), int)
        and not isinstance(c.get("token_count"), bool)
        and c["token_count"] <= 240
        for c in cdrc
    )
)

check(
    "Integrated collection remains unchanged",
    integrated == master + cdrc
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 85)
print("FINAL AUDIT SUMMARY")
print("=" * 85)

passed = sum(1 for _, status in results if status)
failed = sum(1 for _, status in results if not status)

print("Total checks:", len(results))
print("Passed:", passed)
print("Failed:", failed)

if failed:
    print("\nFAILED CHECKS:")

    for name, status in results:
        if not status:
            print(" -", name)

    print("\nFULL INTEGRATED KB AUDIT: FAIL")
    sys.exit(1)

print("\nFULL INTEGRATED KB AUDIT: PASS")
print("Total chunks:", len(integrated))
print("Original master:", len(master))
print("CDRC:", len(cdrc))
print("No files were modified.")
