import pandas as pd
from pathlib import Path

BASE = Path("data/research/GrahakNyay/data/NyayChat")

df = pd.read_excel(
    BASE / "Index of Documents.xlsx",
    sheet_name="Finetuning Corpus Index"
)

# Normalize case numbers for comparison
df["Normalized_Case_No"] = (
    df["Case No."]
    .astype("string")
    .str.strip()
    .str.upper()
)

# Find duplicated case numbers
duplicates = df[
    df["Normalized_Case_No"].duplicated(keep=False)
].copy()

print("TOTAL RECORDS:", len(df))
print("UNIQUE NON-EMPTY CASE NUMBERS:",
      df["Normalized_Case_No"].nunique())

print("RECORDS WITH DUPLICATE CASE NUMBERS:", len(duplicates))

print(
    "DISTINCT DUPLICATED CASE NUMBERS:",
    duplicates["Normalized_Case_No"].nunique()
)

print("\nDUPLICATE FREQUENCY:")
frequency = (
    duplicates.groupby("Normalized_Case_No")
    .size()
    .sort_values(ascending=False)
)

print(frequency.to_string())

# Save a private report for further investigation
output = Path("data/research/duplicate_case_analysis.csv")

duplicates.to_csv(output, index=False)

print("\nREPORT SAVED:", output)