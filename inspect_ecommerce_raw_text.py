from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "ecommerce_rules_raw_english_pages.txt"
)


def main():
    text = INPUT_FILE.read_text(encoding="utf-8")

    print(text)


if __name__ == "__main__":
    main()