from pathlib import Path
from docx import Document

base = Path("data/research/GrahakNyay/data/NyayChat")

for category in ["Complaint", "Affidavits", "MoP", "Notice"]:
    path = base / category / "1.docx"

    print("\n" + "=" * 65)
    print("CATEGORY:", category)
    print("=" * 65)

    doc = Document(path)

    for i, paragraph in enumerate(doc.paragraphs[:20]):
        text = paragraph.text.strip()
        if text:
            print(f"{i}: {text[:250]}")
