from pathlib import Path
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent

PDF_FILE = (
    PROJECT_ROOT
    / "data"
    / "legal_sources"
    / "rules"
    / "consumer_protection_ecommerce_rules_2020.pdf"
)


def main():
    reader = PdfReader(str(PDF_FILE))

    print("Total PDF pages:", len(reader.pages))
    print("English version starts at PDF page 7")

    for index in range(6, min(10, len(reader.pages))):
        text = reader.pages[index].extract_text() or ""

        print("\n" + "=" * 70)
        print(f"PDF PAGE {index + 1}")
        print("=" * 70)
        print(text[:3500])

    print("\nENGLISH CONTENT INSPECTION COMPLETE")


if __name__ == "__main__":
    main()