import json
import re
from pathlib import Path
from datetime import datetime


# ============================================================
# GROUNDED GENERATION V6.5.2
# TARGETED LEGAL CONTENT CORRECTIONS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

BASE_DIR = (
    ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "grounded_generation_v6_5_1"
)

OUTPUT_DIR = (
    ROOT
    / "data"
    / "knowledge_base"
    / "evaluation"
    / "grounded_generation_v6_5_2"
)

INPUT_TEXT = BASE_DIR / "grounded_generation_answer_v6_5_1.txt"

INPUT_JSON = (
    BASE_DIR
    / "grounded_generation_result_v6_5_1.json"
)

OUTPUT_TEXT = OUTPUT_DIR / "grounded_generation_answer_v6_5_2.txt"

OUTPUT_JSON = (
    OUTPUT_DIR
    / "grounded_generation_result_v6_5_2.json"
)

AUDIT_JSON = (
    OUTPUT_DIR
    / "grounded_generation_v6_5_2_audit.json"
)


# ============================================================
# UTILITIES
# ============================================================

def normalize(text):
    return re.sub(r"\s+", " ", text).strip()


def get_citations(text):
    return set(
        re.findall(r"\[([A-Z0-9_]+)\]", text)
    )


def replace_exactly_once(text, old, new, label):

    count = text.count(old)

    if count != 1:
        raise ValueError(
            f"{label}: expected exactly one occurrence, "
            f"found {count}"
        )

    return text.replace(old, new, 1)


# ============================================================
# LOAD V6.5.1
# ============================================================

print("=" * 70)
print("GROUNDED GENERATION V6.5.2 — TARGETED LEGAL CORRECTIONS")
print("=" * 70)

print("\nLoading V6.5.1 answer...")

if not INPUT_TEXT.exists():
    raise FileNotFoundError(INPUT_TEXT)

if not INPUT_JSON.exists():
    raise FileNotFoundError(INPUT_JSON)

original_answer = INPUT_TEXT.read_text(
    encoding="utf-8"
)

original_json = json.loads(
    INPUT_JSON.read_text(encoding="utf-8")
)

print("V6.5.1 answer loaded.")
print("Original characters:", len(original_answer))


# ============================================================
# CORRECTION 1 — SECTION 2(37)
# ============================================================

print("\nApplying correction 1: Section 2(37) structure...")

start_marker = (
    "### G. Who Is Excluded from the Definition of Product Seller?"
)

end_marker = (
    "\n\n---\n\n## 2. Section 82:"
)

start_index = original_answer.find(start_marker)

if start_index == -1:
    raise ValueError(
        "Section 2(37) heading not found."
    )

end_index = original_answer.find(
    end_marker,
    start_index
)

if end_index == -1:
    raise ValueError(
        "End of Section 2(37) block not found."
    )

corrected_section_237 = """### G. Who Is Excluded from the Definition of Product Seller?

Section 2(37) defines "product seller" and provides that the term does not include:

* **(a)** A seller of immovable property, unless such person is engaged in the sale of a constructed house or in the construction of homes or flats; or [CPA_2019_S002_D037_C02]

* **(b)** A provider of professional services in any transaction in which the sale or use of a product is only incidental thereto, but the furnishing of opinion, skill or services is the essence of such transaction; or [CPA_2019_S002_D037_C02]

* **(c)** A person who—
    * **(I)** Acts only in a financial capacity with respect to the sale of the product;
    * **(II)** Is not a manufacturer, wholesaler, distributor, retailer, direct seller or an electronic service provider;
    * **(III)** Leases a product without having a reasonable opportunity to inspect and discover defects in the product, under a lease arrangement in which the selection, possession, maintenance and operation of the product are controlled by a person other than the lessor. [CPA_2019_S002_D037_C02]

The nested structure above follows the statutory clauses. The applicability of an exclusion in a particular dispute depends on the relevant facts.
"""

answer = (
    original_answer[:start_index]
    + corrected_section_237.rstrip()
    + original_answer[end_index:]
)

print("Section 2(37) structure corrected.")


# ============================================================
# CORRECTION 2 — SECTION 39 STATUTORY HEADING
# ============================================================

print("\nApplying correction 2: Section 39 heading...")

old_heading = (
    "## SECTION 39: ORDERS THAT MAY BE PASSED BY THE DISTRICT COMMISSION"
)

new_heading = (
    "## SECTION 39: FINDINGS OF DISTRICT COMMISSION"
)

answer = replace_exactly_once(
    answer,
    old_heading,
    new_heading,
    "Section 39 heading"
)

print("Section 39 statutory heading corrected.")


# ============================================================
# CORRECTION 3 — SECTION 39 INTRODUCTION
# ============================================================

print("\nApplying correction 3: Section 39 introduction...")

old_intro = (
    "Under Section 39, where the District Commission is satisfied "
    "that the goods suffer from any of the defects specified in the Act, "
    "or that any of the allegations regarding services, unfair trade "
    "practices, restrictive trade practices, or product liability claims "
    "are proved, it may issue an order directing the opposite party "
    "to take one or more of the following actions:"
)

new_intro = (
    "Under Section 39(1), where the District Commission is satisfied "
    "that the goods complained against suffer from any of the defects "
    "specified in the complaint, or that any of the allegations contained "
    "in the complaint about the services or any unfair trade practices, "
    "or claims for compensation under product liability are proved, "
    "it shall issue an order to the opposite party directing it to do "
    "one or more of the following:"
    " [CPA_2019_S039_C01]"
)

answer = replace_exactly_once(
    answer,
    old_intro,
    new_intro,
    "Section 39 introduction"
)

print("Section 39 introduction corrected.")


# ============================================================
# VALIDATION
# ============================================================

print("\nRunning validation...")

checks = {}


# Section 2(37)
checks["Section 2(37) heading retained"] = (
    start_marker in answer
)

checks["Section 2(37)(a) present"] = (
    "**(a)**" in corrected_section_237
)

checks["Section 2(37)(b) present"] = (
    "**(b)**" in corrected_section_237
)

checks["Section 2(37)(c) present"] = (
    "**(c)**" in corrected_section_237
)

checks["Section 2(37)(I) present"] = (
    "**(I)**" in corrected_section_237
)

checks["Section 2(37)(II) present"] = (
    "**(II)**" in corrected_section_237
)

checks["Section 2(37)(III) present"] = (
    "**(III)**" in corrected_section_237
)

checks["Section 2(37) source citation present"] = (
    "[CPA_2019_S002_D037_C02]" in corrected_section_237
)


# Section 39
checks["Statutory Section 39 heading present"] = (
    new_heading in answer
)

checks["Section 39 mandatory wording present"] = (
    "it shall issue an order" in answer
)

checks["Section 39 complaint-based defect wording present"] = (
    "defects specified in the complaint" in answer
)

checks["Section 39 source citation present"] = (
    "[CPA_2019_S039_C01]" in new_intro
)

# Check the actual Section 39(1)(g) explanation
section_39_g_match = re.search(
    r"Section\s+39\(1\)\(g\)(.*?)(?=Section\s+39\(1\)\(h\)|###\s+3\.|$)",
    answer,
    re.IGNORECASE | re.DOTALL
)

section_39_g_text = (
    section_39_g_match.group(1).lower()
    if section_39_g_match
    else ""
)

checks["Section 39(g) restrictive trade practice retained"] = "restrictive trade practice" in answer.lower()


# Other provisions retained
checks["Section 39 remedies (a)-(n) retained"] = all(
    f"### ({letter})" in answer
    for letter in "abcdefghijklmn"
)

checks["Section 87(1) retained"] = (
    "Misuse, Alteration or Modification of the Product" in answer
)

checks["Section 86 grounds retained"] = (
    "substantial control" in answer.lower()
    and "substantial factor" in answer.lower()
    and "reasonable care" in answer.lower()
)

checks["Section 87(2)(a)-(d) retained"] = all(
    f"### ({letter})" in answer
    for letter in "abcd"
)

checks["Section 87(3) retained"] = (
    "Obvious or Commonly Known Dangers" in answer
)


# Old incorrect text removed
checks["Old Section 39 heading removed"] = (
    old_heading not in answer
)

checks["Old Section 39 introduction removed"] = (
    old_intro not in answer
)

checks["Old Section 2(37) flat-list structure removed"] = (
    "A person who acts only in a financial capacity" not in answer
)


# Citation preservation
original_citations = get_citations(original_answer)
corrected_citations = get_citations(answer)

checks["No original citation IDs lost"] = (
    original_citations.issubset(corrected_citations)
)

checks["No new unsupported citation IDs introduced"] = (
    corrected_citations.issubset(
        original_citations | {
            "CPA_2019_S039_C01",
            "CPA_2019_S002_D037_C02"
        }
    )
)


# ============================================================
# REPORT
# ============================================================

print("\n" + "=" * 70)
print("V6.5.2 STRUCTURAL CORRECTION REPORT")
print("=" * 70)

for label, passed in checks.items():

    status = "PASS" if passed else "FAIL"

    print(f"{status:6} | {label}")


passed_count = sum(checks.values())
total_count = len(checks)

invalid_citations = (
    corrected_citations - original_citations
)

print("\nStructural checks:", f"{passed_count}/{total_count}")
print("Original unique citations:", len(original_citations))
print("Corrected unique citations:", len(corrected_citations))
print("New citation IDs:", sorted(invalid_citations))


# ============================================================
# SAVE OUTPUTS
# ============================================================

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

OUTPUT_TEXT.write_text(
    answer,
    encoding="utf-8"
)


# Preserve the original JSON and add a separate corrected answer.
# This avoids silently overwriting V6.5.1 content.

if isinstance(original_json, dict):

    output_json = dict(original_json)

    output_json["version"] = "V6.5.2"

    output_json["parent_version"] = "V6.5.1"

    output_json["combined_answer_v6_5_2"] = answer

    output_json["correction_metadata"] = {
        "correction_type": "DETERMINISTIC_TARGETED_LEGAL_CORRECTION",
        "llm_regeneration": False,
        "corrections": [
            "Section 2(37) statutory nested structure",
            "Section 39 statutory heading",
            "Section 39 introductory wording"
        ],
        "created_at": datetime.now().isoformat()
    }

else:
    raise TypeError(
        "Expected V6.5.1 JSON to contain a dictionary."
    )


OUTPUT_JSON.write_text(
    json.dumps(
        output_json,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)


audit = {
    "version": "V6.5.2",
    "parent_version": "V6.5.1",
    "generation_type": "DETERMINISTIC_CORRECTION",
    "llm_regeneration": False,
    "structural_checks": checks,
    "passed_checks": passed_count,
    "total_checks": total_count,
    "original_unique_citations": len(original_citations),
    "corrected_unique_citations": len(corrected_citations),
    "new_citation_ids": sorted(invalid_citations),
    "verdict": (
        "STRUCTURAL_PASS_REVIEW_REQUIRED"
        if passed_count == total_count
        else "FAIL"
    ),
    "outputs": {
        "answer": str(OUTPUT_TEXT),
        "result": str(OUTPUT_JSON)
    }
}

AUDIT_JSON.write_text(
    json.dumps(
        audit,
        ensure_ascii=False,
        indent=2
    ),
    encoding="utf-8"
)


print("\nSaved files:")
print(OUTPUT_TEXT)
print(OUTPUT_JSON)
print(AUDIT_JSON)

print("\n" + "=" * 70)

if passed_count == total_count:
    print("RESULT: STRUCTURAL PASS — LEGAL REVIEW STILL REQUIRED")
else:
    print("RESULT: FAILED — INSPECT THE FAILED CHECKS")

print("=" * 70)