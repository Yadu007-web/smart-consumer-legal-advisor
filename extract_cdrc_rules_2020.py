from pathlib import Path
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent

PDF_FILE = (
    ROOT / "data" / "legal_sources" / "rules"
    / "consumer_commission_and_general_rules_2020.pdf"
)

OUTPUT_DIR = ROOT / "data" / "processed" / "legal_documents"
OUTPUT_FILE = OUTPUT_DIR / "consumer_commission_rules_2020_raw.txt"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

reader = PdfReader(str(PDF_FILE))

# PDF pages 9–16 (zero-based indexes 8–15).
start_page = 8
end_page = 16

extracted_pages = []

for page_index in range(start_page, end_page):
    page_text = reader.pages[page_index].extract_text() or ""

    # PDF page 16 contains the beginning of the separate
    # Consumer Protection (General) Rules after this signature.
    if page_index == 15:
        signature = "AMIT MEHTA, Jt. Secy"

        if signature not in page_text:
            raise ValueError(
                "Expected Commission Rules signature not found "
                "on PDF page 16. Extraction stopped."
            )

        page_text = page_text.split(signature)[0] + signature

    extracted_pages.append(
        f"\n\n{'=' * 70}\n"
        f"PDF PAGE {page_index + 1}\n"
        f"{'=' * 70}\n\n"
        f"{page_text}"
    )

full_text = "\n".join(extracted_pages)

OUTPUT_FILE.write_text(full_text, encoding="utf-8")

print("=" * 65)
print("CORRECTED COMMISSION RULES EXTRACTION")
print("=" * 65)

print("PDF pages:", "9–16")
print("Characters extracted:", len(full_text))
print("Output:", OUTPUT_FILE)

print("\nBOUNDARY VALIDATION")

print(
    "Commission Rules signature included:",
    "AMIT MEHTA, Jt. Secy" in full_text
)

print(
    "General Rules notification excluded:",
    "G.S.R. 449" not in full_text
)

print(
    "Schedule I final section included:",
    "Any other Training" in full_text
)

print("\nEXTRACTION COMPLETE")