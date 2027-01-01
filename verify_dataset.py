from pathlib import Path
import pandas as pd

base = Path("data/research/GrahakNyay/data/NyayChat")

df = pd.read_excel(
    base / "Index of Documents.xlsx",
    sheet_name="Finetuning Corpus Index"
)

categories = {
    "Q & A link": "Chat",
    "Complaint link": "Complaint",
    "Affidavit link": "Affidavits",
    "MoP link": "MoP",
    "Notice link": "Notice"
}

print("=" * 65)
print("PHYSICAL DATASET VERIFICATION")
print("=" * 65)

for column, folder_name in categories.items():

    folder = base / folder_name
    files = list(folder.glob("*.docx"))

    print(f"\nCATEGORY: {folder_name}")
    print("Index records:", df[column].notna().sum())
    print("Physical DOCX files:", len(files))

    print("Sample physical filenames:")
    for file in sorted(files)[:10]:
        print(" ", file.name)

    print("Sample index references:")
    print(df[column].dropna().head(10).tolist())

print("\n" + "=" * 65)
print("VERIFICATION COMPLETE")
print("=" * 65)
