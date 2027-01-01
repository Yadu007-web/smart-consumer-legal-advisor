from pathlib import Path
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parent

PDF_FILE = (
    ROOT / "data" / "legal_sources"
    / "rules" / "consumer_protection_ecommerce_rules_2020.pdf"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed"
    / "ecommerce_rules_raw_english_pages.txt"
)


def main():
    reader = PdfReader(str(PDF_FILE))

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        for index in range(6, len(reader.pages)):
            text = reader.pages[index].extract_text() or ""

            file.write(
                f"\n\n{'=' * 70}\n"
                f"PDF PAGE {index + 1}\n"
                f"{'=' * 70}\n"
            )

            file.write(text)

    print("RAW EXTRACTION COMPLETE")
    print("Pages extracted:", len(reader.pages) - 6)
    print("Output:", OUTPUT_FILE)

    for index in range(6, len(reader.pages)):
        text = reader.pages[index].extract_text() or ""
        print(f"Page {index + 1}: {len(text)} characters")


if __name__ == "__main__":
    main()