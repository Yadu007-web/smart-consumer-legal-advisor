import csv
from pathlib import Path
from copy import deepcopy

SOURCE = Path(
    "data/research/GrahakNyay/data/GeneralQA/"
    "generalqa_corrected_draft_v12.csv"
)

OUTPUT = Path(
    "data/research/GrahakNyay/data/GeneralQA/"
    "generalqa_final_reviewed.csv"
)

if not SOURCE.exists():
    raise FileNotFoundError(f"Source file not found: {SOURCE}")

with SOURCE.open("r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

if not fieldnames or "source_entry_id" not in fieldnames:
    raise ValueError("Unexpected CSV structure.")

if any(row["source_entry_id"] in {
    "GENERAL_054", "GENERAL_055", "GENERAL_056"
} for row in rows):
    raise ValueError("One or more new IDs already exist. Stopping.")

matches = [
    row for row in rows
    if row["source_entry_id"].strip() == "GENERAL_034"
]

if len(matches) != 1:
    raise ValueError(
        f"Expected exactly one GENERAL_034, found {len(matches)}."
    )

original = matches[0]

# ---------------------------------------------------------
# 1. Retain GENERAL_034 as a general overview
# ---------------------------------------------------------

original["Question"] = (
    "What alternative grievance mechanisms are available "
    "to consumers apart from Consumer Commissions?"
)

overview = (
    "Apart from approaching a Consumer Commission, consumers "
    "may have access to sector-specific grievance mechanisms "
    "depending on the nature of the service and the applicable "
    "regulatory framework. These mechanisms may include the "
    "grievance procedures of banks, insurers and telecom service "
    "providers, followed by the relevant regulator or appellate "
    "mechanism where applicable. Eligibility, procedural "
    "requirements and available remedies depend on the sector "
    "and the individual complaint. The National Consumer Helpline "
    "is another pre-litigation grievance-resolution option. "
    "Using a sector-specific mechanism does not automatically "
    "remove any separate remedy available before a Consumer "
    "Commission."
)

original["Answer"] = overview
original["proposed_corrected_answer"] = overview
original["review_status"] = (
    "Revised as a general overview; detailed banking, insurance "
    "and telecom procedures moved to separate entries."
)

original["relevant_provisions_or_sources"] = (
    "National Consumer Helpline; sector-specific grievance "
    "mechanisms described in GENERAL_054, GENERAL_055 and GENERAL_056."
)

original["primary_source_urls"] = (
    "https://consumerhelpline.gov.in/public/contact"
)

# ---------------------------------------------------------
# 2. Create sector-specific entries
# ---------------------------------------------------------

def create_entry(
    source_id,
    entry_number,
    question,
    answer,
    sources,
    urls,
    review_status
):
    row = deepcopy(original)

    row["source_entry_id"] = source_id
    row["source_entry_number"] = str(entry_number)
    row["Question"] = question
    row["Answer"] = answer
    row["proposed_corrected_answer"] = answer
    row["relevant_provisions_or_sources"] = sources
    row["primary_source_urls"] = urls
    row["review_status"] = review_status

    return row


banking_answer = (
    "For an eligible banking complaint, the customer should "
    "first submit a complaint to the bank or other covered "
    "regulated entity and retain the complaint reference and "
    "response. If the complaint is rejected, is not satisfactorily "
    "resolved, or remains unanswered for the period specified "
    "under the applicable RBI framework, the customer may approach "
    "the RBI Ombudsman, subject to the coverage, maintainability "
    "requirements and exclusions of the Reserve Bank – Integrated "
    "Ombudsman Scheme, 2026. The 2026 Scheme came into force on "
    "1 July 2026 and replaced the 2021 Scheme for matters within "
    "its temporal scope. Customers should check the RBI's current "
    "official guidance before filing."
)

insurance_answer = (
    "For an insurance grievance, the policyholder should first "
    "approach the insurer's Grievance Redressal Officer in writing "
    "and retain the acknowledgement and supporting documents. "
    "IRDAI's Bima Bharosa FAQ states that the insurer should "
    "resolve the grievance within 15 days. If it remains unresolved "
    "within two weeks or the response is unsatisfactory, the "
    "policyholder may approach IRDAI through Bima Bharosa, subject "
    "to the applicable procedure. The policyholder may also "
    "approach the Insurance Ombudsman where the complaint meets "
    "the applicable eligibility and jurisdiction requirements. "
    "The appropriate route depends on the nature of the dispute."
)

telecom_answer = (
    "For a telecom complaint, the consumer should first approach "
    "the service provider's Complaint Centre and obtain a docket "
    "number. If dissatisfied with the resolution, or if the "
    "complaint is not resolved within the prescribed period, "
    "the consumer may appeal to the service provider's Appellate "
    "Authority under the applicable procedure. TRAI states that "
    "it does not handle individual consumer complaints directly. "
    "Consumers should therefore follow the provider-level "
    "complaint and appellate mechanism."
)

new_entries = [
    create_entry(
        "GENERAL_054",
        54,
        "How can a consumer escalate an eligible banking complaint "
        "to the RBI Ombudsman?",
        banking_answer,
        "Reserve Bank – Integrated Ombudsman Scheme, 2026; RBI FAQ.",
        "https://www.rbi.org.in/commonman/english/scripts/FAQs.aspx?Id=3407",
        "Official RBI 2026 Scheme and FAQ checked 27 Dec 2026; "
        "eligibility, maintainability and exclusions are conditional."
    ),
    create_entry(
        "GENERAL_055",
        55,
        "How can a policyholder escalate an unresolved insurance "
        "grievance?",
        insurance_answer,
        "IRDAI Bima Bharosa FAQ; Insurance Ombudsman framework.",
        "https://bimabharosa.irdai.gov.in/Home/FAQ",
        "IRDAI Bima Bharosa procedure checked 27 Dec 2026; "
        "Insurance Ombudsman eligibility and jurisdiction are conditional."
    ),
    create_entry(
        "GENERAL_056",
        56,
        "How can a consumer escalate an unresolved telecom complaint?",
        telecom_answer,
        "TRAI complaint FAQ; TRAI grievance redressal mechanism.",
        "https://www.trai.gov.in/faqcategory/complaint;"
        "https://www.trai.gov.in/consumer-info/telecom/grievance-redressal-mechanism",
        "TRAI complaint and appellate procedures checked 27 Dec 2026."
    )
]

# ---------------------------------------------------------
# 3. Update version metadata for the changed records
# ---------------------------------------------------------

for row in [original] + new_entries:
    row["draft_version"] = (
        "GeneralQA sector restructuring | 2026-12-27"
    )

# ---------------------------------------------------------
# 4. Append new entries and validate
# ---------------------------------------------------------

rows.extend(new_entries)

ids = [row["source_entry_id"] for row in rows]

if len(ids) != len(set(ids)):
    raise ValueError("Duplicate source_entry_id detected.")

if len(rows) != 56:
    raise ValueError(
        f"Expected 56 records after adding 3 entries; found {len(rows)}."
    )

for row in rows:
    if not row["Question"].strip():
        raise ValueError("Empty question detected.")

    if not row["proposed_corrected_answer"].strip():
        raise ValueError(
            f"Empty proposed answer: {row['source_entry_id']}"
        )

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

with OUTPUT.open("w", encoding="utf-8-sig", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=fieldnames,
        extrasaction="ignore"
    )
    writer.writeheader()
    writer.writerows(rows)

print("=" * 65)
print("GENERALQA SECTOR RESTRUCTURING")
print("=" * 65)
print(f"Original records: {len(rows) - 3}")
print(f"New records:      {len(new_entries)}")
print(f"Total records:    {len(rows)}")
print()
print("Updated entries:")

for row in [original] + new_entries:
    print(f"  {row['source_entry_id']} - {row['Question']}")

print()
print(f"Output: {OUTPUT}")
print("Original v12 file: UNCHANGED")
print("Duplicate ID check: PASSED")
print("Required answer check: PASSED")
print("=" * 65)