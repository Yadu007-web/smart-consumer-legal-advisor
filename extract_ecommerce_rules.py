import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "ecommerce_rules_cleaned_english.txt"
)

OUTPUT_FILE = (
    ROOT / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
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

SOURCE_NAME = "Consumer Protection (E-Commerce) Rules, 2020"

EXPECTED_RULES = {
    1: "Short title and commencement",
    2: "Scope and Applicability",
    3: "Definitions",
    4: "Duties of e-commerce entities",
    5: "Liabilities of marketplace e-commerce entities",
    6: "Duties of sellers on marketplace",
    7: "Duties and liabilities of inventory e-commerce entities",
    8: "Contravention of rules",
}


def get_page_number(text, position):
    page_pattern = re.compile(r"PDF PAGE (\d+)")
    matches = list(page_pattern.finditer(text[:position]))

    if not matches:
        return None

    return int(matches[-1].group(1))


def main():
    text = INPUT_FILE.read_text(encoding="utf-8")

    matches = list(RULE_PATTERN.finditer(text))

    if len(matches) != 8:
        raise ValueError(
            f"Expected 8 rules, found {len(matches)}."
        )

    records = []

    for index, match in enumerate(matches):
        rule_number = int(match.group(1))
        rule_title = match.group(2)

        if EXPECTED_RULES[rule_number] != rule_title:
            raise ValueError(
                f"Unexpected title for Rule {rule_number}."
            )

        start = match.start()

        if index + 1 < len(matches):
            end = matches[index + 1].start()
        else:
            end = len(text)

        full_text = text[start:end].strip()

        # Remove final notification signature from Rule 8.
        if rule_number == 8:
            signature = "[ F. No. J-10/3/2018-CPU]"
            if signature in full_text:
                full_text = full_text.split(signature)[0].strip()

        start_page = get_page_number(text, start)
        end_page = get_page_number(text, end - 1)

        records.append({
            "rule_id": f"ECOM_2020_R{rule_number:02d}",
            "rule_number": rule_number,
            "rule_title": rule_title,
            "full_text": full_text,
            "source_document": SOURCE_NAME,
            "source_version": "Original Rules, 2020",
            "notification_date": "23 July 2020",
            "notification_number": "G.S.R. 462(E)",
            "source_pages": {
                "start_page": start_page,
                "end_page": end_page
            }
        })

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("RULE EXTRACTION COMPLETE")
    print("Total rules:", len(records))
    print("Output:", OUTPUT_FILE)

    for record in records:
        print(
            f"Rule {record['rule_number']}: "
            f"{record['rule_title']} | "
            f"{len(record['full_text'])} characters | "
            f"Pages {record['source_pages']['start_page']}-"
            f"{record['source_pages']['end_page']}"
        )


if __name__ == "__main__":
    main()