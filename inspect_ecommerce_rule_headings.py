from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "ecommerce_rules_cleaned_english.txt"
)

RULE_PATTERN = re.compile(
    r"(?m)^\s*(\d+)\.\s+"
    r"(Short title and commencement|"
    r"Scope and Applicability|"
    r"Definitions|"
    r"Duties of e-commerce entities|"
    r"Liabilities of marketplace e-commerce entities|"
    r"Duties of sellers on marketplace|"
    r"Duties and liabilities of inventory e-commerce entities|"
    r"Contravention of rules)\s*[.—:-]"
)


def main():
    text = INPUT_FILE.read_text(encoding="utf-8")

    matches = list(RULE_PATTERN.finditer(text))

    print("RULE HEADING INSPECTION")
    print("Total headings found:", len(matches))

    for match in matches:
        print(
            f"Rule {match.group(1)}: "
            f"{match.group(2)}"
        )

    expected = list(range(1, 9))
    actual = [int(match.group(1)) for match in matches]

    print("\nSequential numbering:", actual == expected)

    if actual != expected:
        print("WARNING: Rule headings need investigation.")
    else:
        print("ALL EIGHT RULE HEADINGS VERIFIED")


if __name__ == "__main__":
    main()