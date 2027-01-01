import pandas as pd
from pathlib import Path

BASE = Path("data/research/GrahakNyay/data/NyayChat")

df = pd.read_excel(
    BASE / "Index of Documents.xlsx",
    sheet_name="Finetuning Corpus Index"
)

targets = {
    "Chat": ("Q & A link", 331),
    "MoP": ("MoP link", 316)
}

for category, (column, target) in targets.items():

    print("\n" + "=" * 45)
    print("CATEGORY:", category)
    print("TARGET REFERENCE:", target)
    print("=" * 45)

    matches = df[
        pd.to_numeric(df[column], errors="coerce") == target
    ]

    if matches.empty:
        # Also check string references
        matches = df[
            df[column].astype("string").str.strip()
            == str(target)
        ]

    if matches.empty:
        print("No matching index row found.")
        continue

    for _, row in matches.iterrows():

        print("IIT Folder Number:", row["IIT Folder Numbering"])
        print("Raw document reference:", row[column])
        print("Sector:", row["Sector Name"])

    folder = BASE / ("Chat" if category == "Chat" else "MoP")

    print("\nPhysical files with similar starting IDs:")

    for file in folder.iterdir():
        if file.is_file() and str(target) in file.stem:
            print(file.name)