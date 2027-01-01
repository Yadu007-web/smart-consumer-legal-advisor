import pandas as pd
from pathlib import Path

BASE = Path("data/research/GrahakNyay/data/NyayChat")

input_file = BASE / "Index of Documents.xlsx"

df = pd.read_excel(
    input_file,
    sheet_name="Finetuning Corpus Index"
)

columns = [
    "Case No.",
    "IIT Folder Numbering",
    "Sector Code",
    "Sector Name",
    "Q & A link",
    "Complaint link",
    "Affidavit link",
    "MoP link",
    "Notice link"
]

report = df[columns].copy()

# Rename columns for easier processing
report = report.rename(columns={
    "Q & A link": "Chat_Reference",
    "Complaint link": "Complaint_Reference",
    "Affidavit link": "Affidavit_Reference",
    "MoP link": "MoP_Reference",
    "Notice link": "Notice_Reference"
})

document_columns = [
    "Chat_Reference",
    "Complaint_Reference",
    "Affidavit_Reference",
    "MoP_Reference",
    "Notice_Reference"
]

# Count available document references for each case
report["Available_Document_Count"] = (
    report[document_columns].notna().sum(axis=1)
)

report["Complete_Document_Set"] = (
    report["Available_Document_Count"] == 5
)

output = Path("data/research/case_level_index_report.csv")

report.to_csv(output, index=False)

print("TOTAL CASE RECORDS:", len(report))

print("\nUNIQUE CASE NUMBERS:",
      report["Case No."].nunique())

print("UNIQUE IIT FOLDER NUMBERS:",
      report["IIT Folder Numbering"].nunique())

print("\nDOCUMENT AVAILABILITY:")

for column in document_columns:
    print(
        column,
        ":",
        report[column].notna().sum(),
        "/",
        len(report)
    )

print("\nCOMPLETE DOCUMENT SETS:",
      report["Complete_Document_Set"].sum())

print("\nRECORDS WITH INCOMPLETE DOCUMENT SETS:",
      (~report["Complete_Document_Set"]).sum())

print("\nREPORT SAVED:", output)