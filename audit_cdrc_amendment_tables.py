from pathlib import Path
import re

BASE = Path("data/processed/legal_documents")

FILES = {
    "2022": BASE / "cdrc_amendment_2022_english.txt",
    "2023": BASE / "cdrc_amendment_2023_english.txt",
}

EXPECTED_FEES = [
    "Nil",
    "Rs. 200",
    "Rs. 400",
    "Rs. 1000",
    "Rs. 2000",
    "Rs. 2500",
    "Rs. 3000",
    "Rs. 4000",
    "Rs. 5000",
    "Rs. 6000",
    "Rs. 7500",
]

for year, path in FILES.items():
    text = path.read_text(encoding="utf-8")
    normalized = re.sub(r"\s+", " ", text)

    print("\n" + "=" * 75)
    print(f"CDRC AMENDMENT {year} — FEE TABLE AUDIT")
    print("=" * 75)

    table_start = normalized.find("TABLE")

    if table_start == -1:
        raise ValueError(f"TABLE not found in {path.name}")

    table_text = normalized[table_start:]

    # Print the table and its surrounding notification text.
    closing = table_text.find("[F. No.")
    if closing != -1:
        table_text = table_text[:closing]

    print("\nEXTRACTED TABLE:")
    print(table_text)

    print("\nFEE VALUE CHECKS:")
    missing = []

    for fee in EXPECTED_FEES:
        found = fee.lower() in table_text.lower()
        print(f"{fee}: {'PASS' if found else 'FAIL'}")

        if not found:
            missing.append(fee)

    print("\nCOMMISSION HEADING CHECKS:")

    for heading in [
        "District Commission",
        "State Commission",
        "National Commission",
    ]:
        found = heading.lower() in table_text.lower()
        print(f"{heading}: {'PRESENT' if found else 'NOT PRESENT'}")

    print("\nROW NUMBER CHECKS:")
    rows = re.findall(r"\((\d{1,2})\)", table_text)
    row_numbers = [int(x) for x in rows if 1 <= int(x) <= 11]

    print("Detected row numbers:", row_numbers)
    print("All 11 rows represented:",
          all(i in row_numbers for i in range(1, 12)))

    if missing:
        raise ValueError(f"Missing fees in {year}: {missing}")

    if not all(i in row_numbers for i in range(1, 12)):
        raise ValueError(f"Fee table row audit failed for {year}")

    if year == "2022":
        assert "District Commission".lower() in table_text.lower()
        assert "State Commission".lower() in table_text.lower()
        assert "National Commission".lower() in table_text.lower()

    if year == "2023":
        assert "District Commission".lower() not in table_text.lower()
        assert "State Commission".lower() not in table_text.lower()
        assert "National Commission".lower() not in table_text.lower()

    print(f"\n{year} TABLE AUDIT: PASS")

print("\nBOTH AMENDMENT TABLE AUDITS PASSED")
