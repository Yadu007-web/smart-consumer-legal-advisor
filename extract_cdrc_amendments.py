from pathlib import Path
from pypdf import PdfReader
import re

BASE = Path("data/legal_sources/rules")
OUT = Path("data/processed/legal_documents")
OUT.mkdir(parents=True, exist_ok=True)

SOURCES = [
    {
        "file": BASE / "consumer_protection_cdrc_amendment_2022.pdf",
        "output": OUT / "cdrc_amendment_2022_english.txt",
        "notification": "G.S.R. 892(E)",
        "date_pattern": r"20(?:th)?\s+December,\s*2022",
        "pages": [1, 2],
    },
    {
        "file": BASE / "consumer_protection_cdrc_amendment_2023.pdf",
        "output": OUT / "cdrc_amendment_2023_english.txt",
        "notification": "G.S.R. 606(E)",
        "date_pattern": r"17(?:th)?\s+August,\s*2023",
        "pages": [1, 2],
    },
]

for item in SOURCES:
    reader = PdfReader(str(item["file"]))
    extracted = []

    for page_number in item["pages"]:
        extracted.append(
            reader.pages[page_number].extract_text() or ""
        )

    full_text = "\n\n".join(extracted)

    marker = "MINISTRY OF CONSUMER AFFAIRS"
    position = full_text.find(marker)

    if position == -1:
        raise ValueError(
            f"English notification marker not found: {item['file'].name}"
        )

    english_text = full_text[position:].strip()

    # Normalize whitespace for reliable validation.
    normalized = re.sub(r"\s+", " ", english_text)

    checks = {
        "Notification number": item["notification"].lower()
        in normalized.lower(),

        "Notification date": bool(
            re.search(item["date_pattern"], normalized, re.IGNORECASE)
        ),

        "Consumer Protection": "Consumer Protection".lower()
        in normalized.lower(),

        "Rule 7": "rule 7" in normalized.lower(),

        "Sub-rule (2)": "sub-rule (2)" in normalized.lower(),

        "Fee table": "TABLE".lower() in normalized.lower(),
    }

    print("\n" + "=" * 70)
    print(item["file"].name)
    print("=" * 70)

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    if not all(checks.values()):
        raise ValueError(
            f"Validation failed for {item['file'].name}"
        )

    item["output"].write_text(
        english_text,
        encoding="utf-8"
    )

    print("Characters:", len(english_text))
    print("Saved:", item["output"])

print("\nAMENDMENT ENGLISH EXTRACTION COMPLETE")