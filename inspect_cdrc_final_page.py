from pathlib import Path
from pypdf import PdfReader

pdf = Path(
    "data/legal_sources/rules/consumer_commission_and_general_rules_2020.pdf"
)

reader = PdfReader(str(pdf))

text = reader.pages[15].extract_text() or ""

print("=" * 70)
print("COMPLETE PDF PAGE 16")
print("=" * 70)
print(text)
print("\nPAGE 16 INSPECTION COMPLETE")
