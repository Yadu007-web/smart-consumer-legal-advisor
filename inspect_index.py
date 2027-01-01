import pandas as pd

path = "data/research/GrahakNyay/data/NyayChat/Index of Documents.xlsx"

df = pd.read_excel(path, sheet_name="Finetuning Corpus Index")

# 1. Duplicate case numbers
duplicates = df[df["Case No."].duplicated(keep=False)].sort_values("Case No.")

print("\n========== DUPLICATE CASE NUMBERS ==========")
print("Rows involved:", len(duplicates))
print("Distinct duplicated case numbers:", duplicates["Case No."].nunique())

print(
    duplicates[
        ["Case No.", "IIT Folder Numbering", "Q & A link",
         "Complaint link", "Affidavit link", "MoP link",
         "Notice link", "Sector Name"]
    ].to_string(index=False)
)

# 2. Missing document links
link_columns = [
    "Q & A link",
    "Complaint link",
    "Affidavit link",
    "MoP link",
    "Notice link"
]

print("\n========== MISSING DOCUMENT LINKS ==========")

for column in link_columns:
    missing = df[column].isna().sum()
    print(f"{column}: {missing} missing out of {len(df)}")

# 3. Repeated folder numbers
print("\n========== FOLDER NUMBER CHECK ==========")

print(
    "Duplicate folder numbers:",
    df["IIT Folder Numbering"].duplicated().sum()
)

# 4. Sector names
print("\n========== ORIGINAL SECTOR NAMES ==========")

for sector in sorted(df["Sector Name"].dropna().unique()):
    print(sector)

# 5. Save duplicate records for further inspection
duplicates.to_csv(
    "data/research/duplicate_case_records.csv",
    index=False
)

print("\nDuplicate records saved to data/research/duplicate_case_records.csv")
