import pandas as pd
from pathlib import Path
from collections import Counter

file_path = Path(
    "data/research/GrahakNyay/data/NyayChat/Index of Documents.xlsx"
)

df = pd.read_excel(
    file_path,
    sheet_name="Finetuning Corpus Index"
)

columns = [
    "Q & A link",
    "Complaint link",
    "Affidavit link",
    "MoP link",
    "Notice link"
]

for column in columns:
    print("\n" + "=" * 70)
    print(f"COLUMN: {column}")
    print("=" * 70)

    values = df[column]

    print("Total rows:", len(values))
    print("Non-empty cells:", values.notna().sum())
    print("Empty cells:", values.isna().sum())

    # Count the Python data types
    types = Counter(
        type(value).__name__
        for value in values
        if pd.notna(value)
    )
    print("\nValue types:", dict(types))

    # Identify values that cannot be interpreted as numbers
    invalid_values = []

    for row_index, value in values.items():
        if pd.isna(value):
            continue

        try:
            int(float(value))
        except (ValueError, TypeError):
            invalid_values.append((row_index + 2, repr(value)))

    print("\nValues that are not numeric:", len(invalid_values))

    print("\nFirst 20 non-numeric values:")
    for row_number, value in invalid_values[:20]:
        print(f"Excel row {row_number}: {value}")

    print("\nFirst 15 non-empty values:")
    for value in values.dropna().head(15):
        print(repr(value))