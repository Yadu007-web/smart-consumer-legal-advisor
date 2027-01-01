import pandas as pd
from pathlib import Path

BASE = Path("data/research/GrahakNyay/data/NyayChat")

df = pd.read_excel(
    BASE / "Index of Documents.xlsx",
    sheet_name="Finetuning Corpus Index"
)

df["Normalized_Case_No"] = (
    df["Case No."]
    .astype("string")
    .str.strip()
    .str.upper()
)

# Separate missing case numbers
missing = df[df["Normalized_Case_No"].isna()]

# Find genuine duplicate case-number groups
valid = df[df["Normalized_Case_No"].notna()]

duplicates = valid[
    valid["Normalized_Case_No"].duplicated(keep=False)
]

print("MISSING CASE NUMBER RECORDS:", len(missing))
print("GENUINE DUPLICATE RECORDS:", len(duplicates))
print(
    "DISTINCT DUPLICATE CASE GROUPS:",
    duplicates["Normalized_Case_No"].nunique()
)

print("\nDUPLICATE GROUP ANALYSIS")

for case_no, group in duplicates.groupby("Normalized_Case_No"):

    print("\n------------------------------")
    print("RECORD COUNT:", len(group))

    print(
        "UNIQUE IIT FOLDER NUMBERS:",
        group["IIT Folder Numbering"].nunique()
    )

    print(
        "UNIQUE SECTOR NAMES:",
        group["Sector Name"].nunique()
    )

    document_columns = [
        "Q & A link",
        "Complaint link",
        "Affidavit link",
        "MoP link",
        "Notice link"
    ]

    for column in document_columns:
        print(
            column,
            "unique references:",
            group[column].nunique()
        )

# Save the detailed report locally
output = Path("data/research/duplicate_case_groups.csv")
duplicates.to_csv(output, index=False)

print("\nREPORT SAVED:", output)