import re
from pypdf import PdfReader

PDF_PATH = "data/legal_sources/acts/consumer_protection_act_2019.pdf"

reader = PdfReader(PDF_PATH)

text = "\n".join(
    page.extract_text() or ""
    for page in reader.pages
)

lines = text.splitlines()

pattern = re.compile(r"^\s*(\d{1,3})\.\s+(.+)")

found = []
started = False

for line in lines:
    match = pattern.match(line)

    if not match:
        continue

    number = int(match.group(1))
    title = match.group(2)

    if not started:
        if number == 1 and "Short title" in title:
            started = True
        else:
            continue

    # Stop after reaching Section 107.
    if number == 107 and "Repeal and savings" in title:
        found.append(number)
        break

    found.append(number)

print("DETECTED HEADINGS:", len(found))
print("UNIQUE NUMBERS:", len(set(found)))
print("FIRST:", found[:10])
print("LAST:", found[-10:])

missing = sorted(set(range(1, 108)) - set(found))

duplicates = sorted(
    number for number in set(found)
    if found.count(number) > 1
)

print("MISSING:", missing)
print("DUPLICATES:", duplicates)

if len(found) == 107 and not missing and not duplicates:
    print("\nVALIDATION PASSED")
else:
    print("\nVALIDATION FAILED")