import hashlib
import re
from pathlib import Path
from difflib import SequenceMatcher
from docx import Document

BASE = Path("data/research/GrahakNyay/data/NyayChat")

DUPLICATES = {
    "Chat": [
        ["296.docx", "296(1).docx"]
    ],
    "Affidavits": [
        ["110.docx", "110(1).docx"],
        ["186.docx", "186(1).docx"]
    ],
    "MoP": [
        ["165 - MoP.docx", "165-MoP.docx"],
        ["186.docx", "186(1).docx"]
    ],
    "Notice": [
        ["183.docx", "183(1).docx"]
    ],
    "Complaint": [
        ["51.docx", "51_legal notice for case number 51.docx"]
    ]
}


def calculate_hash(path):
    sha256 = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(4096), b""):
            sha256.update(chunk)

    return sha256.hexdigest()


def extract_text(path):
    document = Document(path)

    parts = []

    for paragraph in document.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text.strip())

    for table in document.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text.strip())

    text = "\n".join(parts)

    # Normalize whitespace for comparison
    text = re.sub(r"\s+", " ", text).strip()

    return text


for category, groups in DUPLICATES.items():

    print("\n" + "=" * 75)
    print("CATEGORY:", category)
    print("=" * 75)

    folder = BASE / category

    for group in groups:

        print("\nFiles:", group)

        paths = [folder / name for name in group]

        if not all(path.exists() for path in paths):
            print("ERROR: One or more files not found.")
            continue

        results = []

        for path in paths:

            text = extract_text(path)

            results.append({
                "name": path.name,
                "size": path.stat().st_size,
                "hash": calculate_hash(path),
                "text": text
            })

        for result in results:

            print("\nFilename:", result["name"])
            print("Size (bytes):", result["size"])
            print("SHA-256:", result["hash"])
            print("Extracted text characters:", len(result["text"]))

        first = results[0]
        second = results[1]

        similarity = SequenceMatcher(
            None,
            first["text"],
            second["text"]
        ).ratio() * 100

        print("\nComparison:")
        print("Identical binary files:", first["hash"] == second["hash"])
        print("Text similarity: {:.2f}%".format(similarity))

        print("-" * 75)