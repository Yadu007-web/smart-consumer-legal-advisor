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

valid = df[df["Normalized_Case_No"].notna()]

duplicates = valid[
    valid["Normalized_Case_No"].duplicated(keep=False)
]

groups = duplicates.groupby("Normalized_Case_No")

same_sector = 0
different_sector = 0
same_notice = 0
different_notice = 0
missing_notice = 0

for _, group in groups:

    if group["Sector Name"].nunique(dropna=True) == 1:
        same_sector += 1
    else:
        different_sector += 1

    notice = group["Notice link"]

    if notice.isna().any():
        missing_notice += 1
    elif notice.nunique() == 1:
        same_notice += 1
    else:
        different_notice += 1

print("TOTAL DUPLICATE GROUPS:", len(groups))

print("\nSECTOR COMPARISON")
print("Same sector:", same_sector)
print("Different sectors:", different_sector)

print("\nNOTICE REFERENCE COMPARISON")
print("Same notice reference:", same_notice)
print("Different notice references:", different_notice)
print("At least one missing notice reference:", missing_notice)

print("\nMISSING CASE NUMBERS:", df["Case No."].isna().sum())