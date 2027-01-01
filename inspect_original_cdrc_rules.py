from pathlib import Path
from pypdf import PdfReader

pdf_path = Path(
    "data/legal_sources/rules/consumer_commission_and_general_rules_2020.pdf"
)

print("=" * 65)
print("ORIGINAL CONSUMER COMMISSION RULES — PDF INSPECTION")
print("=" * 65)

with open(pdf_path, "rb") as f:
    signature = f.read(5)

print("PDF signature:", signature)

if signature != b"%PDF-":
    raise ValueError("Invalid PDF signature")

reader = PdfReader(str(pdf_path))
print("Total pages:", len(reader.pages))

terms = [
    "G.S.R. 448(E)",
    "Consumer Protection (Consumer Disputes Redressal Commissions) Rules, 2020",
    "Consumer Disputes Redressal Commissions",
    "Manner of filing complaint",
    "Fees for filing complaint",
    "General Rules",
]

for term in terms:
    print("\nSEARCH:", term)
    found = False

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if term.lower() in page_text.lower():
            print("Found on PDF page:", page_number)
            found = True

    if not found:
        print("No match found.")

print("\nFIRST 5 PAGES — TEXT PREVIEW")

for i, page in enumerate(reader.pages[:5], start=1):
    print("\n" + "-" * 55)
    print("PDF PAGE:", i)
    print("-" * 55)
    print((page.extract_text() or "")[:2500])

print("\nINSPECTION COMPLETE")
