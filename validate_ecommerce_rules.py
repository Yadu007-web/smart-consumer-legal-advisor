import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "processed"
    / "consumer_protection_ecommerce_rules_2020.json"
)


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    print("E-COMMERCE RULES VALIDATION")
    print("Total records:", len(records))

    expected_ids = [
        f"ECOM_2020_R{i:02d}"
        for i in range(1, 9)
    ]

    actual_ids = [record["rule_id"] for record in records]

    print("Unique IDs:", len(set(actual_ids)))
    print("Correct IDs:", actual_ids == expected_ids)

    required_fields = [
        "rule_id",
        "rule_number",
        "rule_title",
        "full_text",
        "source_document",
        "source_version",
        "notification_date",
        "notification_number",
        "source_pages",
    ]

    missing_fields = []

    for record in records:
        for field in required_fields:
            if field not in record or record[field] in (None, ""):
                missing_fields.append(
                    f"{record.get('rule_id')}: {field}"
                )

    print("Missing fields:", missing_fields)

    empty_rules = [
        record["rule_id"]
        for record in records
        if not record["full_text"].strip()
    ]

    print("Empty rules:", empty_rules)

    invalid_pages = []

    for record in records:
        pages = record["source_pages"]
        if (
            pages["start_page"] is None
            or pages["end_page"] is None
            or pages["start_page"] > pages["end_page"]
        ):
            invalid_pages.append(record["rule_id"])

    print("Invalid page ranges:", invalid_pages)

    print("\nRULE TEXT CHECKS")

    for record in records:
        text = record["full_text"]
        print(
            f"Rule {record['rule_number']}: "
            f"{len(text)} characters | "
            f"Sub-rules: {text.count('(')}"
        )

    # Important provisions that must be present.
    checks = {
        "Rule 3 definitions": "e-commerce entity" in records[2]["full_text"],
        "Rule 4 grievance officer": "grievance officer" in records[3]["full_text"],
        "Rule 5 marketplace sellers": "marketplace e-commerce entity" in records[4]["full_text"],
        "Rule 6 seller duties": "unfair trade practice" in records[5]["full_text"],
        "Rule 7 inventory duties": "inventory e-commerce entity" in records[6]["full_text"],
        "Rule 8 contravention": "Consumer Protection Act, 2019" in records[7]["full_text"],
    }

    for name, passed in checks.items():
        print(f"{name}: {passed}")

    all_checks = (
        len(records) == 8
        and actual_ids == expected_ids
        and not missing_fields
        and not empty_rules
        and not invalid_pages
        and all(checks.values())
    )

    print("\nVALIDATION RESULT:")
    print("VALIDATION PASSED" if all_checks else "VALIDATION FAILED")


if __name__ == "__main__":
    main()