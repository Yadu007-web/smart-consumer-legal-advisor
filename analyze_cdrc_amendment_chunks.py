from pathlib import Path
from transformers import AutoTokenizer
import re

BASE = Path("data/processed/legal_documents")

tokenizer = AutoTokenizer.from_pretrained(
    "sentence-transformers/all-MiniLM-L6-v2"
)

FILES = {
    "2022": BASE / "cdrc_amendment_2022_english.txt",
    "2023": BASE / "cdrc_amendment_2023_english.txt",
}

def count_tokens(text):
    return len(
        tokenizer(
            text,
            add_special_tokens=True,
            truncation=False
        )["input_ids"]
    )


def clean_text(text):
    text = re.sub(
        r"\[?(?:भाग|PART)\s+II.*?\]\s*",
        " ",
        text,
        flags=re.IGNORECASE
    )
    return re.sub(r"\s+", " ", text).strip()


def extract_fee_rows(table):
    # Match only actual fee rows beginning with Upto or Above.
    pattern = re.compile(
        r"\((\d{1,2})\)\s*((?:Upto|Above)\b.*?)"
        r"(?=\s*\(\d{1,2}\)\s*(?:Upto|Above)\b"
        r"|\s*(?:District|State|National)\s+Commission\b"
        r"|\s*\[F\.\s*No\."
        r"|$)",
        re.IGNORECASE
    )

    rows = []

    for match in pattern.finditer(table):
        number = int(match.group(1))
        content = match.group(2).strip()

        if 1 <= number <= 11:
            rows.append((number, content))

    return rows


for year, path in FILES.items():
    text = path.read_text(encoding="utf-8")
    normalized = clean_text(text)

    table_pos = normalized.find("TABLE")

    if table_pos == -1:
        raise ValueError(f"TABLE missing in {path.name}")

    preamble = normalized[:table_pos].strip()
    table_and_footer = normalized[table_pos:]

    # Stop before notification signature and footer.
    footer_match = re.search(
        r"\[F\.\s*No\.",
        table_and_footer,
        re.IGNORECASE
    )

    if footer_match:
        table = table_and_footer[:footer_match.start()].strip()
    else:
        raise ValueError(f"Notification footer boundary missing: {year}")

    rows = extract_fee_rows(table)

    print("\n" + "=" * 75)
    print(f"AMENDMENT {year} — CORRECTED TOKEN ANALYSIS")
    print("=" * 75)

    print("Preamble tokens:", count_tokens(preamble))
    print("Table heading tokens:", count_tokens(
        "TABLE Sl. No. Value of goods or services paid as consideration "
        "Amount of fee payable"
    ))

    print("\nCOMMISSION HEADINGS:")

    for heading in [
        "District Commission",
        "State Commission",
        "National Commission",
    ]:
        present = heading.lower() in table.lower()
        print(f"{heading}: {'PRESENT' if present else 'ABSENT'}")

    print("\nFEE ROWS:")

    for number, content in rows:
        print(
            f"Row {number:02d} | "
            f"{count_tokens(content):3d} tokens | "
            f"{content}"
        )

    print("\nTotal detected fee rows:", len(rows))

    expected_numbers = list(range(1, 12))
    actual_numbers = [number for number, _ in rows]

    if actual_numbers != expected_numbers:
        raise ValueError(
            f"Incorrect fee row sequence for {year}: {actual_numbers}"
        )

    print("Fee row sequence: PASS")

    if year == "2022":
        for heading in [
            "District Commission",
            "State Commission",
            "National Commission",
        ]:
            if heading.lower() not in table.lower():
                raise ValueError(f"Missing 2022 heading: {heading}")

    if year == "2023":
        for heading in [
            "District Commission",
            "State Commission",
            "National Commission",
        ]:
            if heading.lower() in table.lower():
                raise ValueError(
                    f"Unexpected Commission heading in 2023: {heading}"
                )

    print(f"\nAMENDMENT {year} ANALYSIS: PASS")

print("\nBOTH AMENDMENT ANALYSES PASSED")