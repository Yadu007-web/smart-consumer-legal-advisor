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
    "Chat": ("Q & A link", BASE / "Chat"),
    "Complaint": ("Complaint link", BASE / "Complaint"),
    "Affidavits": ("Affidavit link", BASE / "Affidavits"),
    "MoP": ("MoP link", BASE / "MoP"),
    "Notice": ("Notice link", BASE / "Notice"),
}


def extract_number(value):
    if pd.isna(value):
        return None

    match = re.match(r"^\s*(\d+)", str(value))

    return int(match.group(1)) if match else None


for category, (column, folder) in CATEGORIES.items():

    print("\n" + "=" * 45)
    print("CATEGORY:", category)
    print("=" * 45)

    indexed = defaultdict(list)

    for value in df[column].dropna():
        number = extract_number(value)

        if number is not None:
            indexed[number].append(str(value))

    physical = defaultdict(list)

    for file in folder.iterdir():

        if file.is_file() and file.suffix.lower() in [".docx", ".odt"]:
            number = extract_number(file.stem)

            if number is not None:
                physical[number].append(file.name)

    index_ids = set(indexed.keys())
    physical_ids = set(physical.keys())

    matched = index_ids & physical_ids
    missing = index_ids - physical_ids
    unreferenced = physical_ids - index_ids

    ambiguous = {
        number: files
        for number, files in physical.items()
        if len(files) > 1
    }

    print("Unique indexed IDs:", len(index_ids))
    print("Unique physical IDs:", len(physical_ids))
    print("Matched numeric IDs:", len(matched))
    print("Index IDs without physical match:", sorted(missing))
    print("Physical IDs without index reference:", sorted(unreferenced))
    print("IDs with multiple physical files:", len(ambiguous))

    for number, files in ambiguous.items():
        print("Multiple files for ID", number, ":", files)