from pathlib import Path
from datetime import datetime
import json

FILE = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_with_amendments_chunks.json"
)

chunks = json.loads(FILE.read_text(encoding="utf-8"))

by_id = {c["chunk_id"]: c for c in chunks}

passed = 0
failed = 0


def check(description, condition):
    global passed, failed

    status = "PASS" if condition else "FAIL"
    print(f"{description}: {status}")

    if condition:
        passed += 1
    else:
        failed += 1


print("=" * 75)
print("CDRC AMENDMENT CHRONOLOGY AND LEGAL RELATIONSHIP AUDIT")
print("=" * 75)

# --------------------------------------------------
# 1. Identify original Rule 7 chunks
# --------------------------------------------------

original_rule7 = [
    c for c in chunks
    if c.get("rule_number") == 7
    and c.get("source_version") == "Original Rules, 2020"
]

print("\n1. ORIGINAL RULE 7(2020)")
print("-" * 75)

print("Original Rule 7 chunks:", len(original_rule7))

for c in original_rule7:
    print("\nChunk ID:", c["chunk_id"])
    print("Type:", c["chunk_type"])
    print("Sub-rule:", c.get("sub_rule"))
    print("Fee category:", c.get("fee_category"))
    print("Text:", c["text"][:500])

check(
    "Original Rule 7 chunks exist",
    len(original_rule7) > 0
)

check(
    "Original Rule 7 belongs to 2020 version",
    all(
        c["source_version"] == "Original Rules, 2020"
        for c in original_rule7
    )
)

# --------------------------------------------------
# 2. Identify amendments
# --------------------------------------------------

amendments_2022 = [
    c for c in chunks
    if c.get("amendment_year") == 2022
]

amendments_2023 = [
    c for c in chunks
    if c.get("amendment_year") == 2023
]

check("2022 amendment has 4 chunks", len(amendments_2022) == 4)
check("2023 amendment has 3 chunks", len(amendments_2023) == 3)

# --------------------------------------------------
# 3. Verify amendment relationships
# --------------------------------------------------

for year, records in [
    (2022, amendments_2022),
    (2023, amendments_2023)
]:
    check(
        f"{year}: linked to principal Rules, 2020",
        all(
            c.get("amends_document") ==
            "Consumer Protection (Consumer Disputes Redressal Commissions) Rules, 2020"
            for c in records
        )
    )

    check(
        f"{year}: all amend Rule 7(2)",
        all(
            c.get("amended_provision") == "Rule 7(2)"
            for c in records
        )
    )

# --------------------------------------------------
# 4. Verify substitution language
# --------------------------------------------------

preamble_2022 = by_id["CDRC_AMENDMENT_2022_PREAMBLE"]["text"]
preamble_2023 = by_id["CDRC_AMENDMENT_2023_PREAMBLE"]["text"]

check(
    "2022 replaces the Rule 7(2) Table",
    "in rule 7, in sub-rule (2), for the Table"
    in preamble_2022
    and "following Table shall be substituted"
    in preamble_2022
)

check(
    "2023 further replaces the Rule 7(2) Table",
    "further to amend"
    in preamble_2023
    and "in rule 7, in sub-rule (2), for the Table"
    in preamble_2023
    and "following Table shall be substituted"
    in preamble_2023
)

# --------------------------------------------------
# 5. Verify notification chronology
# --------------------------------------------------

date_2020 = datetime.strptime(
    "15 July 2020", "%d %B %Y"
)

date_2022 = datetime.strptime(
    by_id["CDRC_AMENDMENT_2022_PREAMBLE"]["effective_date"],
    "%d %B %Y"
)

date_2023 = datetime.strptime(
    by_id["CDRC_AMENDMENT_2023_PREAMBLE"]["effective_date"],
    "%d %B %Y"
)

check(
    "2020 original precedes 2022 amendment",
    date_2020 < date_2022
)

check(
    "2022 amendment precedes 2023 amendment",
    date_2022 < date_2023
)

print("\nChronology:")
print("Original Rules notification:", date_2020.strftime("%d %B %Y"))
print("2022 amendment effective:", date_2022.strftime("%d %B %Y"))
print("2023 amendment effective:", date_2023.strftime("%d %B %Y"))

# --------------------------------------------------
# 6. Verify fee table versions
# --------------------------------------------------

original_fee_chunks = [
    c for c in original_rule7
    if c.get("chunk_type") == "consumer_commission_fee_table"
]

amendment_fee_chunks = [
    c for c in chunks
    if c.get("chunk_type") == "consumer_commission_fee_amendment"
]

fee_2022 = [
    c for c in amendment_fee_chunks
    if c.get("amendment_year") == 2022
]

fee_2023 = [
    c for c in amendment_fee_chunks
    if c.get("amendment_year") == 2023
]

print("\nFee table versions:")
print("Original 2020 fee chunks:", len(original_fee_chunks))
print("2022 amendment fee chunks:", len(fee_2022))
print("2023 amendment fee chunks:", len(fee_2023))

check(
    "Original fee table is retained",
    len(original_fee_chunks) > 0
)

check(
    "2022 replacement fee table is retained",
    len(fee_2022) == 3
)

check(
    "2023 replacement fee table is retained",
    len(fee_2023) == 2
)

# --------------------------------------------------
# 7. Verify latest collected version
# --------------------------------------------------

check(
    "2023 is the latest amendment year represented",
    max(
        c.get("amendment_year", 0)
        for c in chunks
    ) == 2023
)

# --------------------------------------------------
# 8. Ensure historical versions are preserved
# --------------------------------------------------

check(
    "Original 2020 version remains available",
    any(
        c.get("source_version") == "Original Rules, 2020"
        for c in chunks
    )
)

check(
    "2022 version remains available",
    any(
        c.get("source_version") == "2022 Amendment"
        for c in chunks
    )
)

check(
    "2023 version remains available",
    any(
        c.get("source_version") == "2023 Amendment"
        for c in chunks
    )
)

# --------------------------------------------------
# Final report
# --------------------------------------------------

print("\n" + "=" * 75)
print("FINAL AUDIT SUMMARY")
print("=" * 75)

print("Checks passed:", passed)
print("Checks failed:", failed)

if failed == 0:
    print("\nCHRONOLOGY AUDIT: PASS")
else:
    print("\nCHRONOLOGY AUDIT: FAIL")

print(
    "\nNote: 2023 is the latest amendment represented "
    "in this collection, not a certification that no later "
    "amendment exists."
)