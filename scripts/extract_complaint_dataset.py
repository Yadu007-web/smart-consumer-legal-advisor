import re
import pandas as pd

from pathlib import Path
from docx import Document


PROJECT_ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = (
    PROJECT_ROOT
    / "data"
    / "research"
    / "GrahakNyay"
    / "data"
    / "NyayChat"
)

COMPLAINT_DIR = BASE_DIR / "Complaint"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_text(file_path):

    document = Document(file_path)

    paragraphs = [
        paragraph.text.strip()
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)


def build_file_map():

    file_map = {}

    for file in COMPLAINT_DIR.glob("*.docx"):

        match = re.match(r"^\s*(\d+)", file.stem)

        if match:

            folder_id = str(int(match.group(1)))

            file_map.setdefault(folder_id, []).append(file)

    return file_map


def main():

    df = pd.read_excel(BASE_DIR / "Index of Documents.xlsx")

    file_map = build_file_map()

    records = []

    skipped = []

    for _, row in df.iterrows():

        folder_id = str(int(row["IIT Folder Numbering"]))

        candidates = file_map.get(folder_id, [])

        if not candidates:

            skipped.append(folder_id)
            continue

        exact_file = COMPLAINT_DIR / f"{folder_id}.docx"

        if exact_file in candidates:

            selected_file = exact_file

        elif len(candidates) == 1:

            selected_file = candidates[0]

        else:

            print(f"AMBIGUOUS FOLDER: {folder_id}")
            skipped.append(folder_id)
            continue

        try:

            text = extract_text(selected_file)

            if len(text.strip()) < 100:

                print(f"Insufficient text: {folder_id}")
                skipped.append(folder_id)
                continue

            records.append({

                "folder_id": folder_id,

                "sector_code": int(row["Sector Code"]),

                "sector_name": str(row["Sector Name"]).strip(),

                "source_filename": selected_file.name,

                "complaint_text": text,

                "character_count": len(text)

            })

        except Exception as error:

            print(f"Failed folder {folder_id}: {error}")
            skipped.append(folder_id)

    result = pd.DataFrame(records)

    output_path = OUTPUT_DIR / "complaint_dataset_raw.csv"

    result.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n========== EXTRACTION SUMMARY ==========")

    print("Indexed records:", len(df))
    print("Successfully extracted:", len(result))
    print("Skipped:", len(skipped))
    print("Skipped folders:", skipped)
    print("Output:", output_path)


if __name__ == "__main__":
    main()