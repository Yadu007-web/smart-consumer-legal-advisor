import re
from pypdf import PdfReader

PDF_PATH = "data/legal_sources/acts/consumer_protection_act_2019.pdf"

reader = PdfReader(PDF_PATH)

pattern = re.compile(r"^\s*(\d{1,3})\.\s+(.+)")

found = []
expected_number = 1

for page_number, page in enumerate(reader.pages, start=1):

    text = page.extract_text() or ""

    for line in text.splitlines():

        match = pattern.match(line)

        if not match:
            continue

        number = int(match.group(1))
        title = match.group(2).strip()

        # Section 1 marks the beginning of actual provisions.
        if expected_number == 1:
            if (
                number == 1
                and "Short title" in title
                and page_number >= 6
            ):
                found.append((number, title, page_number))
                expected_number = 2

            continue

        # Accept only the next expected section number.
        if number == expected_number:

            found.append((number, title, page_number))
            expected_number += 1

        # Stop after Section 107.
        if expected_number == 108:
            break

    if expected_number == 108:
        break


print("ACTUAL PROVISION CANDIDATES:", len(found))

for number, title, page in found:
    print(f"Section {number} | PDF page {page} | {title}")

numbers = [item[0] for item in found]

print("\nUNIQUE SECTION NUMBERS:", len(set(numbers)))
print("MISSING:", sorted(set(range(1, 108)) - set(numbers)))

if len(found) == 107 and len(set(numbers)) == 107:
    print("\nVALIDATION PASSED")
else:
    print("\nVALIDATION FAILED")