import re
import hashlib
from pathlib import Path
from difflib import SequenceMatcher
from docx import Document
import pandas as pd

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


def extract_text(path):
    doc = Document(path)

    parts = []

    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            parts.append(paragraph.text)

    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    parts.append(cell.text)

    return "\n".join(parts)


def normalize(text):
    text = text.casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


results = []

for category, groups in DUPLICATES.items():

    folder = BASE / category

    for group in groups:

        path1 = folder / group[0]
        path2 = folder / group[1]

        text1 = normalize(extract_text(path1))
        text2 = normalize(extract_text(path2))

        matcher = SequenceMatcher(None, text1, text2)

        inserted = 0
        deleted = 0
        replaced = 0

        for tag, i1, i2, j1, j2 in matcher.get_opcodes():

            if tag == "insert":
                inserted += j2 - j1

            elif tag == "delete":
                deleted += i2 - i1

            elif tag == "replace":
                replaced += max(i2 - i1, j2 - j1)

        results.append({
            "Category": category,
            "File_1": group[0],
            "File_2": group[1],
            "Normalized_Text_Identical": text1 == text2,
            "Similarity_Percent": round(matcher.ratio() * 100, 2),
            "Text_1_Characters": len(text1),
            "Text_2_Characters": len(text2),
            "Inserted_Characters": inserted,
            "Deleted_Characters": deleted,
            "Replaced_Characters": replaced,
            "Normalized_SHA256_1": hashlib.sha256(
                text1.encode("utf-8")
            ).hexdigest(),
            "Normalized_SHA256_2": hashlib.sha256(
                text2.encode("utf-8")
            ).hexdigest()
        })


report = pd.DataFrame(results)

output = Path("data/research/duplicate_text_comparison.csv")
report.to_csv(output, index=False)

print("\nDUPLICATE TEXT COMPARISON")
print("=" * 75)

print(report[[
    "Category",
    "File_1",
    "File_2",
    "Normalized_Text_Identical",
    "Similarity_Percent",
    "Inserted_Characters",
    "Deleted_Characters",
    "Replaced_Characters"
]].to_string(index=False))

print("\nDetailed report saved to:", output)