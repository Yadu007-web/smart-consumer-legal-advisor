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


def extract_number(value):
    if pd.isna(value):
        return None

    value = str(value).strip()

    match = re.match(r"^\s*(\d+)", value)

    if match:
        return int(match.group(1))

    return None


for category, column in CATEGORIES.items():

    folder = BASE / category

    print("\n" + "=" * 70)
    print("CATEGORY:", category)
    print("=" * 70)

    index_numbers = defaultdict(list)

    for row_index, value in df[column].items():

        if pd.isna(value):
            continue

        number = extract_number(value)

        if number is not None:
            index_numbers[number].append({
                "row": row_index + 2,
                "reference": str(value)
            })

    physical_numbers = defaultdict(list)

    for file in folder.glob("*.docx"):

        number = extract_number(file.name)

        if number is not None:
            physical_numbers[number].append(file.name)

    index_ids = set(index_numbers)
    physical_ids = set(physical_numbers)

    matching_ids = index_ids & physical_ids
    missing_ids = index_ids - physical_ids
    unindexed_ids = physical_ids - index_ids

    print("Unique index numbers:", len(index_ids))
    print("Unique physical numbers:", len(physical_ids))
    print("Numbers present in both:", len(matching_ids))

    print("\nIndex numbers without physical matches:")

    for number in sorted(missing_ids):
        print(number, index_numbers[number])

    print("\nPhysical numbers absent from index:")

    for number in sorted(unindexed_ids):
        print(number, physical_numbers[number])

    print("\nIndex references with different physical filenames:")

    for number in sorted(matching_ids):

        references = index_numbers[number]
        filenames = physical_numbers[number]

        for reference in references:

            ref = reference["reference"].strip().casefold()

            if ref.isdigit():
                expected = ref + ".docx"
            else:
                expected = ref

                if not expected.endswith(".docx"):
                    expected += ".docx"

            if expected not in [f.casefold() for f in filenames]:

                print(
                    f"Number {number}: "
                    f"Excel={reference['reference']} | "
                    f"Physical={filenames}"
                )

    print("\nMultiple physical files with the same number:")

    for number, filenames in sorted(physical_numbers.items()):

        if len(filenames) > 1:
            print(number, filenames)
            