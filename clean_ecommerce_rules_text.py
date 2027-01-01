from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "ecommerce_rules_raw_english_pages.txt"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed"
    / "ecommerce_rules_cleaned_english.txt"
)


def main():
    raw_text = INPUT_FILE.read_text(encoding="utf-8")

    pages = re.split(
        r"={70}\s*PDF PAGE (\d+)\s*={70}",
        raw_text
    )

    cleaned_pages = []

    for i in range(1, len(pages), 2):
        page_number = int(pages[i])
        page_text = pages[i + 1]

        # Page 7: retain only the English notification onwards.
        if page_number == 7:
            marker = "MINISTRY OF CONSUMER AFFAIRS"
            if marker not in page_text:
                raise ValueError("English starting marker not found.")

            page_text = page_text[page_text.index(marker):]

        # Convert Hindi list markers into their English equivalents.
        replacements = {
            "(क)": "(a)",
            "(ख)": "(b)",
            "(ग)": "(c)",
            "(घ)": "(d)",
            "(ङ)": "(e)",
            "(च)": "(f)",
        }

        for old, new in replacements.items():
            page_text = page_text.replace(old, new)

        # Remove lines containing Hindi/Devanagari characters.
        lines = page_text.splitlines()

        english_lines = []

        for line in lines:
            stripped = line.strip()

            # Remove lines containing Hindi/Devanagari characters.
            if re.search(r"[\u0900-\u097F]", line):
                continue

            # Remove Gazette page headers.
            if "THE GAZETTE OF INDIA" in stripped:
                continue

            # Remove Government Printing Press publication footer.
            if stripped.startswith("Uploaded by Dte. of Printing"):
                continue

            if stripped.startswith("and Published by the Controller"):
                continue

            english_lines.append(line)

        page_text = "\n".join(english_lines).strip()

        cleaned_pages.append(
            f"\n{'=' * 70}\n"
            f"PDF PAGE {page_number}\n"
            f"{'=' * 70}\n"
            f"{page_text}\n"
        )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_FILE.write_text(
        "\n".join(cleaned_pages),
        encoding="utf-8"
    )

    print("CLEANING COMPLETE")
    print("Pages processed:", len(cleaned_pages))
    print("Output:", OUTPUT_FILE)

    for page in cleaned_pages:
        match = re.search(r"PDF PAGE (\d+)", page)
        print(
            f"Page {match.group(1)}: "
            f"{len(page)} characters"
        )
    text = OUTPUT_FILE.read_text(encoding="utf-8")

    print("\nENCODING VALIDATION")
    print("Correct em dash:", text.count("—"))
    print("Corrupted sequence:", text.count("â€”"))

if __name__ == "__main__":
    main()