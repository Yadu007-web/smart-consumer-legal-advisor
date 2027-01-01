import pandas as pd
import re
from pathlib import Path
from collections import defaultdict

BASE = Path("data/research/GrahakNyay/data/NyayChat")

df = pd.read_excel(
    BASE / "Index of Documents.xlsx",
    sheet_name="Finetuning Corpus Index"
)

CATEGORIES = {
    "Chat": "Q & A link",
    "Complaint": "Complaint link",
    "Affidavits": "Affidavit link",
    "MoP": "MoP link",
    "Notice": "Notice link"
}


def normalize(value):
    """Normalize filenames for case-insensitive matching."""
    value = str(value).strip()
    value = re.sub(r"\s+", " ", value)
    return value.casefold()


def get_reference_key(value):
    if pd.isna(value):
        return None

    value = str(value).strip()

    # Numeric reference: 31 -> 31.docx
    if re.fullmatch(r"\d+", value):
        return normalize(value + ".docx")

    # Filename reference with or without extension
    if not value.lower().endswith(".docx"):
        value += ".docx"

    return normalize(value)


summary = []

for category, column in CATEGORIES.items():

    folder = BASE / category

    print("\n" + "=" * 70)
    print("CATEGORY:", category)
    print("=" * 70)

    # Build lookup of actual physical filenames
    physical_lookup = defaultdict(list)

    for file in folder.glob("*.docx"):
        physical_lookup[normalize(file.name)].append(file.name)

    matched_files = set()
    missing_references = []
    duplicate_matches = []

    for row_index, value in df[column].items():

        if pd.isna(value):
            continue

        key = get_reference_key(value)

        if key in physical_lookup:
            matched_files.add(key)

            if len(physical_lookup[key]) > 1:
                duplicate_matches.append(
                    (row_index + 2, value, physical_lookup[key])
                )
        else:
            missing_references.append(
                (row_index + 2, value)
            )

    unreferenced_files = []

    for key, filenames in physical_lookup.items():
        if key not in matched_files:
            unreferenced_files.extend(filenames)

    multiple_versions = {
        key: names
        for key, names in physical_lookup.items()
        if len(names) > 1
    }

    print("Index non-empty references:", df[column].notna().sum())
    print("Physical DOCX files:", sum(
        len(files) for files in physical_lookup.values()
    ))
    print("Successfully matched references:", len(matched_files))
    print("Missing references:", len(missing_references))
    print("Unreferenced physical files:", len(unreferenced_files))

    print("\nMissing references:")
    for row, value in missing_references:
        print(f"Excel row {row}: {value}")

    print("\nUnreferenced physical files:")
    for filename in sorted(unreferenced_files):
        print(filename)

    print("\nMultiple files with identical normalized names:")
    print(multiple_versions)

    summary.append({
        "Category": category,
        "Index_References": int(df[column].notna().sum()),
        "Physical_DOCX_Files": sum(
            len(files) for files in physical_lookup.values()
        ),
        "Matched_References": len(matched_files),
        "Missing_References": len(missing_references),
        "Unreferenced_Files": len(unreferenced_files),
        "Duplicate_Normalized_Names": len(multiple_versions)
    })


report = pd.DataFrame(summary)

output = Path("data/research/file_mapping_report_v3.csv")
report.to_csv(output, index=False)

print("\n" + "=" * 70)
print("FINAL SUMMARY")
print("=" * 70)

print(report.to_string(index=False))
print("\nSaved:", output)