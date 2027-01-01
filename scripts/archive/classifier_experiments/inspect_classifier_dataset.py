import pandas as pd

df = pd.read_csv(
    "data/processed/complaint_dataset_anonymized.csv"
)

print("\n========== SECTOR MAPPING ==========")

mapping = (
    df.groupby("sector_code")["sector_name"]
    .agg(lambda x: sorted(x.unique().tolist()))
)

for code, names in mapping.items():
    count = (df["sector_code"] == code).sum()
    print(f"{code}: {names} | Records: {count}")

print("\n========== COMPLAINT TEXT LENGTH ==========")

print(df["character_count"].describe())

print("\n========== TEXT QUALITY ==========")

print("Empty complaints:",
      (df["complaint_text"].str.strip() == "").sum())

print("Complaints below 100 characters:",
      (df["character_count"] < 100).sum())

print("Complaints below 500 characters:",
      (df["character_count"] < 500).sum())

print("\n========== DATASET SUMMARY ==========")

print("Total records:", len(df))
print("Unique sector codes:", df["sector_code"].nunique())
print("Unique folder IDs:", df["folder_id"].nunique())