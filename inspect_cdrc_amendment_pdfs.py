from pathlib import Path
from pypdf import PdfReader

files = [
    Path("data/legal_sources/rules/consumer_protection_cdrc_amendment_2022.pdf"),
    Path("data/legal_sources/rules/consumer_protection_cdrc_amendment_2023.pdf")
]

for file in files:
    print("\n" + "=" * 75)
    print(file.name)
    print("=" * 75)

    reader = PdfReader(str(file))
    print("PDF pages:", len(reader.pages))

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""

        print(f"\n--- PDF PAGE {i + 1} ---")
        print(text[:3500])

print("\nAMENDMENT PDF INSPECTION COMPLETE")
