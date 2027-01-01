from pathlib import Path
from pypdf import PdfReader

folder = Path("data/legal_sources/rules")

files = [
    folder / "consumer_protection_cdrc_amendment_2022.pdf",
    folder / "consumer_protection_cdrc_amendment_2023.pdf",
]

for path in files:
    print("\n" + "=" * 65)
    print("FILE:", path.name)
    print("=" * 65)

    if not path.exists():
        print("ERROR: File not found")
        continue

    with open(path, "rb") as f:
        signature = f.read(5)

    print("PDF signature:", signature)

    if signature != b"%PDF-":
        print("INVALID PDF FILE")
        continue

    reader = PdfReader(str(path))
    print("Pages:", len(reader.pages))

    for i, page in enumerate(reader.pages[:3]):
        text = page.extract_text() or ""
        print("\n--- PAGE", i + 1, "---")
        print(text[:1800])

print("\nINSPECTION COMPLETE")
