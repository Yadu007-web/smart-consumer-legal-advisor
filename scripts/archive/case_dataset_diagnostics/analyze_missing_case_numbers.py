import pandas as pd
from pathlib import Path

BASE = Path("data/research/GrahakNyay/data/NyayChat")

df = pd.read_excel(
    BASE / "Index of Documents.xlsx",
    sheet_name="Finetuning Corpus Index"
)

missing = df[df["Case No."].isna()].copy()

document_columns = [
    "Q & A link",
    "Complaint link",
    "Affidavit link",
    "MoP link",
    "Notice link"
]

print("MISSING CASE NUMBER RECORDS:", len(missing))

print("\nDOCUMENT REFERENCE AVAILABILITY")

for column in document_columns:
    print(
        column,
        ":",
        missing[column].notna().sum(),
        "/",
        len(missing)
    )

print("\nSECTOR AVAILABILITY")
print("Available sector names:", missing["Sector Name"].notna().sum())

print("\nUNIQUE IIT FOLDER NUMBERS:",
      missing["IIT Folder Numbering"].nunique())

print("\nDOCUMENT COMPLETENESS")

missing["Available_References"] = (
    missing[document_columns].notna().sum(axis=1)
)

print(
    missing["Available_References"]
    .value_counts()
    .sort_index()
    .to_string()
)

# Save private report without displaying personal information
output = Path("data/research/missing_case_number_analysis.csv")
missing.to_csv(output, index=False)

print("\nREPORT SAVED:", output)