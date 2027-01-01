from pathlib import Path
from pypdf import PdfReader

pdf_path = Path(
    "data/legal_sources/Consumer_Protection_Act_2019.pdf.pdf"
)

reader = PdfReader(str(pdf_path))

terms = [
    "Consumer Protection (Consumer Disputes Redressal Commissions) Rules, 2020",
    "Consumer Disputes Redressal Commissions Rules",
    "Manner of filing complaint",
    "Fees for filing complaint",
]

print("PDF:", pdf_path.name)
print("Total pages:", len(reader.pages))

for term in terms:
    print("\nSEARCH:", term)
    found = False

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if term.lower() in page_text.lower():
            print("Found on PDF page:", page_number)
            found = True

    if not found:
        print("No exact match found.")
