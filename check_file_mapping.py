from pathlib import Path
from collections import Counter
import pandas as pd
import re

base = Path("data/research/GrahakNyay/data/NyayChat")

df = pd.read_excel(
    base / "Index of Documents.xlsx",
    sheet_name="Finetuning Corpus Index"
)

categories = {
    "Q & A link": "Chat",
    "Complaint link": "Complaint",
    "Affidavit link": "Affidavits",
    "MoP link": "MoP",
    "Notice link": "Notice"
}

reports = []

for column, folder_name in categories.items():

    folder = base / folder_name
    files = list(folder.glob("*.docx"))

    # Extract document numbers from filenames.
    file_map = {}

    for file in files:
        match = re.match(r"^(\d+)(?:\(\d+\))?\.docx$", file.name)

        if match:
            number = int(match.group(1))
            file_map.setdefault(number, []).append(file.name)

    references = []

    for value in df[column].dropna():
        try:
            references.append(int(float(value)))
        except (ValueError, TypeError):
            pass

    reference_counts = Counter(references)

    missing_files = sorted(
        set(references) - set(file_map)
    )

    unindexed_files = sorted(
        [
            name for number, names in file_map.items()
            if number not in set(references)
            for name in names
        ]
    )

    duplicate_references = {
        number: count
        for number, count in reference_counts.items()
        if count > 1
    }

    multiple_versions = {
        number: names
        for number, names in file_map.items()
        if len(names) > 1
    }

    print("\n" + "=" * 60)
    print("CATEGORY:", folder_name)
    print("=" * 60)

    print("Index references:", len(references))
    print("Physical DOCX files:", len(files))
    print("Unique reference numbers:", len(set(references)))
    print("Missing physical files:", missing_files)
    print("Unindexed physical files:", unindexed_files)
    print("Repeated index references:", duplicate_references)
    print("Multiple physical versions:", multiple_versions)

    reports.append({
        "Category": folder_name,
        "Index_References": len(references),
        "Physical_Files": len(files),
        "Unique_References": len(set(references)),
        "Missing_Files": len(missing_files),
        "Unindexed_Files": len(unindexed_files),
        "Repeated_References": len(duplicate_references),
        "Multiple_Versions": len(multiple_versions)
    })

report_df = pd.DataFrame(reports)

output = Path("data/research/file_mapping_report.csv")
report_df.to_csv(output, index=False)

print("\nSUMMARY")
print(report_df.to_string(index=False))
print("\nReport saved to:", output)
