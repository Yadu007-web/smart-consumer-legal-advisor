from pathlib import Path
from pypdf import PdfReader

path = Path(
    "data/legal_sources/rules/consumer_commission_and_general_rules_2020.pdf"
)

reader = PdfReader(str(path))

for i in range(5, len(reader.pages)):
    page_text = reader.pages[i].extract_text() or ""

    print("\n" + "=" * 65)
    print("PDF PAGE:", i + 1)
    print("=" * 65)
    print(page_text[:1800])

print("\nPAGE BOUNDARY INSPECTION COMPLETE")
