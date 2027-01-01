from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent

INPUT_FILE = (
    ROOT / "data" / "processed" / "legal_documents"
    / "consumer_commission_rules_2020_raw.txt"
)

text = INPUT_FILE.read_text(encoding="utf-8")

print("=" * 70)
print("CONSUMER COMMISSION RULES — STRUCTURAL AUDIT")
print("=" * 70)

# Identify numbered rule headings.
rule_pattern = re.compile(
    r"(?m)^\s*(\d{1,2})\.\s+(.+)$"
)

matches = list(rule_pattern.finditer(text))

found_rules = {}

for match in matches:
    number = int(match.group(1))
    heading = match.group(2).strip()

    if 1 <= number <= 18 and number not in found_rules:
        found_rules[number] = heading

print("\nRULE HEADINGS")
print("-" * 70)

for number in range(1, 19):
    if number in found_rules:
        print(f"Rule {number}: {found_rules[number]}")
    else:
        print(f"Rule {number}: NOT DETECTED")

missing_rules = [
    number for number in range(1, 19)
    if number not in found_rules
]

print("\nRULE COMPLETENESS")
print("-" * 70)
print("Rules detected:", len(found_rules), "/ 18")
print("Missing rule numbers:", missing_rules)

# Check important provisions and document markers.
checks = {
    "Rule 7 fee provision": "Fees for filing complaint",
    "Rule 8 electronic filing": "Manner of filing complaints electronically",
    "Rule 11 State Commission appeal": "appeal before State Commission",
    "Rule 12 National Commission procedure": "National Commission",
    "Rule 13 National Commission appeal": "appeal",
    "Rule 18 reporting": "State Commission",
    "Fee table": "Value of goods or services paid as consideration",
    "Schedule I": "Schedule I",
    "Final schedule section": "Any other Training",
    "Notification signature": "AMIT MEHTA, Jt. Secy",
}

print("\nIMPORTANT CONTENT CHECKS")
print("-" * 70)

for label, phrase in checks.items():
    print(f"{label}: {'FOUND' if phrase.lower() in text.lower() else 'NOT FOUND'}")

# Print relevant sections for manual review.
phrases_to_inspect = [
    "Fees for filing complaint",
    "Manner of filing complaints electronically",
    "Value of goods or services paid as consideration",
    "Schedule I",
]

print("\nSELECTED CONTENT PREVIEW")
print("-" * 70)

for phrase in phrases_to_inspect:
    position = text.lower().find(phrase.lower())

    print(f"\n[{phrase}]")

    if position == -1:
        print("Phrase not found.")
    else:
        print(text[max(0, position - 250):position + 1000])

print("\n" + "=" * 70)
print("AUDIT SUMMARY")
print("=" * 70)
print("Total characters:", len(text))
print("Missing rule numbers:", missing_rules)
print("AUDIT SCRIPT COMPLETE")
