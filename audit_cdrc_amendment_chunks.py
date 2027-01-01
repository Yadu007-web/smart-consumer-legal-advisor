from pathlib import Path
import json

FILE = Path(
    "data/knowledge_base/chunks/cdrc_amendment_chunks.json"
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
print("CDRC AMENDMENT FINAL CONTENT AUDIT")
print("=" * 75)

# --------------------------------------------------
# Structural checks
# --------------------------------------------------

check("Exactly 7 chunks", len(chunks) == 7)

check(
    "Unique chunk IDs",
    len({c["chunk_id"] for c in chunks}) == 7
)

check(
    "No empty chunks",
    all(c.get("text", "").strip() for c in chunks)
)

check(
    "All chunks within 240 tokens",
    all(c.get("token_count", 999) <= 240 for c in chunks)
)

chunks_2022 = [
    c for c in chunks
    if c.get("amendment_year") == 2022
]

chunks_2023 = [
    c for c in chunks
    if c.get("amendment_year") == 2023
]

check("2022 has exactly 4 chunks", len(chunks_2022) == 4)
check("2023 has exactly 3 chunks", len(chunks_2023) == 3)

# --------------------------------------------------
# Notification metadata
# --------------------------------------------------

for year, number, effective_date in [
    (2022, "G.S.R. 892(E)", "21 December 2022"),
    (2023, "G.S.R. 606(E)", "17 August 2023"),
]:
    year_chunks = [
        c for c in chunks
        if c.get("amendment_year") == year
    ]

    combined = " ".join(c["text"] for c in year_chunks)

    preamble = next(
        c for c in year_chunks
        if c["chunk_type"] == "legal_amendment"
    )

    check(
        f"{year}: notification number",
        number in combined
    )

    check(
        f"{year}: effective date metadata",
        preamble.get("effective_date") == effective_date
    )

    check(
        f"{year}: Gazette publication commencement clause",
        "date of their publication in the Official Gazette"
        in preamble["text"]
    )

    check(
        f"{year}: amended provision Rule 7(2)",
        all(
            c.get("amended_provision") == "Rule 7(2)"
            for c in year_chunks
        )
    )
# --------------------------------------------------
# 2022 table structure
# --------------------------------------------------

district = by_id["CDRC_AMENDMENT_2022_FEE_DISTRICT"]["text"]
state = by_id["CDRC_AMENDMENT_2022_FEE_STATE"]["text"]
national = by_id["CDRC_AMENDMENT_2022_FEE_NATIONAL"]["text"]

check(
    "2022 District group contains rows 1-4",
    all(f"({i})" in district for i in range(1, 5))
)

check(
    "2022 State group contains rows 5-6",
    "(5)" in state and "(6)" in state
)

check(
    "2022 National group contains rows 7-11",
    all(f"({i})" in national for i in range(7, 12))
)

check(
    "2022 Commission labels preserved",
    all(
        label in " ".join(
            c["text"] for c in chunks_2022
        )
        for label in [
            "District Commission",
            "State Commission",
            "National Commission"
        ]
    )
)

check(
    "2022 District chunk has no trailing State label",
    not district.strip().endswith("State Commission")
)

check(
    "2022 State chunk has no trailing National label",
    not state.strip().endswith("National Commission")
)

# --------------------------------------------------
# 2023 table structure
# --------------------------------------------------

first_2023 = by_id[
    "CDRC_AMENDMENT_2023_FEE_R01_R05"
]["text"]

second_2023 = by_id[
    "CDRC_AMENDMENT_2023_FEE_R06_R11"
]["text"]

combined_2023_table = first_2023 + " " + second_2023

check(
    "2023 first chunk contains rows 1-5",
    all(f"({i})" in first_2023 for i in range(1, 6))
)

check(
    "2023 second chunk contains rows 6-11",
    all(f"({i})" in second_2023 for i in range(6, 12))
)

check(
    "2023 Commission headings not invented",
    not any(
        label in combined_2023_table
        for label in [
            "District Commission",
            "State Commission",
            "National Commission"
        ]
    )
)

# --------------------------------------------------
# Fee bands and amounts
# --------------------------------------------------

expected_rows = [
    ("Upto Rupees Five Lakh", "Nil"),
    ("Above Rupees Five Lakh and upto Rupees Ten Lakh", "Rs. 200"),
    ("Above Rupees Ten Lakh and upto Rupees Twenty Lakh", "Rs. 400"),
    ("Above Rupees Twenty Lakh and upto Rupees Fifty Lakh", "Rs. 1000"),
    ("Above Rupees Fifty Lakh and upto Rupees One Crore", "Rs. 2000"),
    ("Above Rupees One Crore and upto Rupees Two Crore", "Rs. 2500"),
    ("Above Rupees Two Crore and upto Rupees Four Crore", "Rs. 3000"),
    ("Above Rupees Four Crore and upto Rupees Six Crore", "Rs. 4000"),
    ("Above Rupees Six Crore and upto Rupees Eight Crore", "Rs. 5000"),
    ("Above Rupees Eight Crore and upto Rupees Ten Crore", "Rs. 6000"),
    ("Above Rupees Ten Crore", "Rs. 7500"),
]

for year, year_chunks in [
    (2022, chunks_2022),
    (2023, chunks_2023),
]:
    combined = " ".join(c["text"] for c in year_chunks)

    valid = all(
        band in combined and amount in combined
        for band, amount in expected_rows
    )

    check(
        f"{year}: all 11 fee bands and amounts",
        valid
    )

# --------------------------------------------------
# Artefact and metadata checks
# --------------------------------------------------

all_text = " ".join(c["text"] for c in chunks)

artefacts = [
    "भाग II",
    "खण् ड 3(i)",
    "भारत का राजपत्र",
    "भा II",
]

check(
    "No Hindi Gazette page artefacts",
    not any(x in all_text for x in artefacts)
)

check(
    "2023 preamble page metadata is correct",
    by_id["CDRC_AMENDMENT_2023_PREAMBLE"]["source_pages"]
    == {"start_page": 2, "end_page": 2}
)

check(
    "All source page ranges are valid",
    all(
        c["source_pages"]["start_page"]
        <= c["source_pages"]["end_page"]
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
    print("\nAMENDMENT AUDIT: PASS")
    print("2022 and 2023 amendment chunks are structurally validated.")
else:
    print("\nAMENDMENT AUDIT: FAIL")
    print("Review the failed checks before proceeding.")