from pathlib import Path
from docx import Document

base = Path("data/research/GrahakNyay/data/NyayChat")

categories = ["Chat", "Complaint", "Affidavits", "MoP", "Notice"]

for category in categories:
    folder = base / category
    files = sorted(folder.glob("*.docx"))

    print("\n" + "=" * 70)
    print(f"CATEGORY: {category} | Total files: {len(files)}")
    print("=" * 70)

    for path in files[:2]:
        print(f"\nFILE: {path.name}")

        try:
            doc = Document(path)
            paragraphs = [
                p.text.strip()
                for p in doc.paragraphs
                if p.text.strip()
            ]

            print("Paragraph count:", len(paragraphs))

            for paragraph in paragraphs[:12]:
                print(paragraph[:500])

        except Exception as e:
            print("Could not read:", e)
