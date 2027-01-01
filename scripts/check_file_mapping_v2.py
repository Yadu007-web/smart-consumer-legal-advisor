import pandas as pd
import re
from pathlib import Path
from collections import defaultdict, Counter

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

all_results = []

def extract_reference(value):
    """Extract document number from values such as 31 or 31.docx."""
    if pd.isna(value):
        return None

    value = str(value).strip()

    match = re.fullmatch(r"(\d+)(?:\.docx)?", value, re.IGNORECASE)

    if match:
        return int(match.group(1))

    return None


def inspect_category(category, column):
    folder = BASE / category

    print("\n" + "=" * 65)
    print(f"CATEGORY: {category}")
    print("=" * 65)

    references = []

    invalid_values = []

    for row_index, value in df[column].items():
        number = extract_reference(value)

        if number is not None:
            references.append(number)
        elif pd.notna(value):
            invalid_values.append((row_index + 2, str(value)))

    reference_counts = Counter(references)
    reference_ids = set(references)

    # Find physical DOCX files
    physical_files = defaultdict(list)
    unmatched_files = []

    for file in folder.glob("*.docx"):
        match = re.fullmatch(
            r"(\d+)(?:\((\d+)\))?\.docx",
            file.name,
            re.IGNORECASE
        )

        if match:
            number = int(match.group(1))
            physical_files[number].append(file.name)
        else:
            unmatched_files.append(file.name)

    physical_ids = set(physical_files.keys())

    missing_files = sorted(reference_ids - physical_ids)
    unreferenced_ids = sorted(physical_ids - reference_ids)

    multiple_versions = {
        number: sorted(names)
        for number, names in physical_files.items()
        if len(names) > 1
    }

    repeated_references = {
        number: count
        for number, count in reference_counts.items()
        if count > 1
    }

    print("Index rows:", len(df))
    print("Non-empty references:", df[column].notna().sum())
    print("Successfully parsed references:", len(references))
    print("Unique reference numbers:", len(reference_ids))
    print("Physical DOCX files:", sum(len(v) for v in physical_files.values()))
    print("Unique physical document numbers:", len(physical_ids))

    print("\nIndex references without matching physical files:")
    print(missing_files)

    print("\nPhysical document numbers not referenced in index:")
    print(unreferenced_ids)

    print("\nRepeated index references:")
    print(repeated_references)

    print("\nMultiple physical versions:")
    print(multiple_versions)

    print("\nUnmatched filenames:")
    print(unmatched_files)

    print("\nInvalid index values:")
    print(invalid_values[:20])
    print("Total invalid values:", len(invalid_values))

    all_results.append({
        "Category": category,
        "Index_NonEmpty": int(df[column].notna().sum()),
        "Parsed_References": len(references),
        "Unique_References": len(reference_ids),
        "Physical_DOCX_Files": sum(len(v) for v in physical_files.values()),
        "Unique_Physical_Numbers": len(physical_ids),
        "Missing_Physical_Matches": len(missing_files),
        "Unreferenced_Physical_Numbers": len(unreferenced_ids),
        "Repeated_References": len(repeated_references),
        "Multiple_Versions": len(multiple_versions),
        "Invalid_Values": len(invalid_values)
    })


for category, column in CATEGORIES.items():
    inspect_category(category, column)


report = pd.DataFrame(all_results)

output = Path("data/research/file_mapping_report_v2.csv")
report.to_csv(output, index=False)

print("\n" + "=" * 65)
print("FINAL SUMMARY")
print("=" * 65)

print(report.to_string(index=False))
print("\nReport saved to:", output)