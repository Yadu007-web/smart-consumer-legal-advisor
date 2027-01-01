import json
import re
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_2" /
    "grounded_generation_result_v6_2.json"
)

OUTPUT_PATH = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_2" /
    "grounded_generation_v6_2_corrected_audit.json"
)


# ============================================================
# APPROVED SUBSECTION CITATION MAP
# ============================================================

SUBSECTION_MAP = {

    "Section 39(1)(a)": "CPA_2019_S039_C01",
    "Section 39(1)(b)": "CPA_2019_S039_C01",
    "Section 39(1)(c)": "CPA_2019_S039_C01",

    "Section 39(1)(d)": "CPA_2019_S039_C02",
    "Section 39(1)(e)": "CPA_2019_S039_C02",
    "Section 39(1)(f)": "CPA_2019_S039_C02",

    "Section 39(1)(g)": "CPA_2019_S039_C03",
    "Section 39(1)(h)": "CPA_2019_S039_C03",
    "Section 39(1)(i)": "CPA_2019_S039_C03",
    "Section 39(1)(j)": "CPA_2019_S039_C03",

    "Section 39(1)(k)": "CPA_2019_S039_C04",
    "Section 39(1)(l)": "CPA_2019_S039_C04",
    "Section 39(1)(m)": "CPA_2019_S039_C04",
    "Section 39(1)(n)": "CPA_2019_S039_C04",

    "Section 86(a)": "CPA_2019_S086__V2EMB01",
    "Section 86(b)": "CPA_2019_S086__V2EMB01",
    "Section 86(c)": "CPA_2019_S086__V2EMB01",
    "Section 86(d)": "CPA_2019_S086__V2EMB01",
    "Section 86(e)": "CPA_2019_S086__V2EMB02",

    "Section 87(1)": "CPA_2019_S087__V2EMB01",
    "Section 87(2)(a)": "CPA_2019_S087__V2EMB01",
    "Section 87(2)(b)": "CPA_2019_S087__V2EMB01",
    "Section 87(2)(c)": "CPA_2019_S087__V2EMB02",
    "Section 87(2)(d)": "CPA_2019_S087__V2EMB02",
    "Section 87(3)": "CPA_2019_S087__V2EMB02",
}


# ============================================================
# UTILITIES
# ============================================================

def extract_citations(text):

    return re.findall(
        r"\[([A-Z0-9_]+)\]",
        text
    )


def normalize_label(label):

    return re.sub(
        r"\s+",
        " ",
        label.strip()
    ).lower()


def find_subsection_bullet(answer, subsection):

    """
    Recognises bullet lines such as:

    - Section 86(a): Explanation. [ID]
    - **Section 86(a):** Explanation. [ID]

    Does not mistake a subsection mentioned in ordinary
    prose or an example for a subsection bullet.
    """

    escaped = re.escape(subsection)

    pattern = (
        r"^\s*[-*]\s+"
        r"\**\s*"
        + escaped
        + r"\s*\**\s*:"
    )

    matching_lines = []

    for line in answer.splitlines():

        if re.search(
            pattern,
            line,
            re.IGNORECASE
        ):

            matching_lines.append(line.strip())

    return matching_lines


def extract_heading_section(answer, heading):

    """
    Returns text beginning at a particular numbered heading
    and ending immediately before the next numbered heading.
    """

    lines = answer.splitlines()

    start_index = None

    heading_pattern = re.compile(
        r"^\s*#{1,6}\s*"
        + re.escape(heading)
        + r"\b",
        re.IGNORECASE
    )

    for index, line in enumerate(lines):

        if heading_pattern.search(line):

            start_index = index
            break

    if start_index is None:
        return ""

    collected = []

    for line in lines[start_index:]:

        if (
            collected
            and re.match(
                r"^\s*#{1,6}\s*\d+\.",
                line
            )
        ):
            break

        collected.append(line)

    return "\n".join(collected)


# ============================================================
# LOAD RESULT
# ============================================================

def load_result():

    if not INPUT_PATH.exists():

        raise FileNotFoundError(
            f"V6.2 result not found:\n{INPUT_PATH}"
        )

    with open(
        INPUT_PATH,
        "r",
        encoding="utf-8"
    ) as f:

        result = json.load(f)

    answer = result.get("answer", "")

    if not answer.strip():

        raise ValueError(
            "Saved V6.2 answer is empty."
        )

    evidence_ids = set(
        result.get("evidence_ids", [])
    )

    return result, answer, evidence_ids


# ============================================================
# AUDIT 1: SUBSECTION BULLETS AND CITATIONS
# ============================================================

def audit_subsections(answer, evidence_ids):

    print("\n" + "=" * 70)
    print("AUDIT 1: SUBSECTION BULLETS AND CITATIONS")
    print("=" * 70)

    results = []

    for subsection, expected_id in SUBSECTION_MAP.items():

        lines = find_subsection_bullet(
            answer,
            subsection
        )

        if not lines:

            status = "MISSING_BULLET"
            found_ids = []

        else:

            found_ids = sorted({
                citation
                for line in lines
                for citation in extract_citations(line)
            })

            if expected_id not in found_ids:

                status = (
                    "WRONG_CITATION"
                    if found_ids
                    else "MISSING_CITATION"
                )

            elif expected_id not in evidence_ids:

                status = "EXPECTED_ID_NOT_IN_EVIDENCE"

            else:

                status = "PASS"

        results.append({

            "subsection": subsection,
            "expected_id": expected_id,
            "found_ids": found_ids,
            "matching_lines": lines,
            "status": status,
        })

        print(
            f"{subsection}: {status} | "
            f"Expected: {expected_id} | "
            f"Found: {found_ids}"
        )

    counts = {

        "total": len(results),

        "passed": sum(
            x["status"] == "PASS"
            for x in results
        ),

        "missing_bullets": sum(
            x["status"] == "MISSING_BULLET"
            for x in results
        ),

        "missing_citations": sum(
            x["status"] == "MISSING_CITATION"
            for x in results
        ),

        "wrong_citations": sum(
            x["status"] == "WRONG_CITATION"
            for x in results
        ),
    }

    print("\nSubsection summary:")

    for key, value in counts.items():
        print(f"{key}: {value}")

    return {
        "results": results,
        "summary": counts,
    }


# ============================================================
# AUDIT 2: GENERAL CITATION VALIDITY
# ============================================================

def audit_general_citations(answer, evidence_ids):

    print("\n" + "=" * 70)
    print("AUDIT 2: GENERAL CITATION VALIDITY")
    print("=" * 70)

    citations = extract_citations(answer)

    unique = sorted(set(citations))

    invalid = sorted({
        citation
        for citation in unique
        if citation not in evidence_ids
    })

    checks = {

        "At least one citation":
            len(citations) > 0,

        "All citations exist in supplied evidence":
            len(invalid) == 0,

        "No Section 86 parent citation":
            "CPA_2019_S086" not in unique,

        "No Section 87 parent citation":
            "CPA_2019_S087" not in unique,

        "No invented Section 84 child IDs":
            not any(
                x.startswith("CPA_2019_S084_")
                for x in unique
            ),

        "No invented Section 85 child IDs":
            not any(
                x.startswith("CPA_2019_S085_")
                for x in unique
            ),

        "Section 2(35) explicitly referenced":
            bool(re.search(
                r"Section\s+2\s*\(\s*35\s*\)",
                answer,
                re.IGNORECASE
            )),
    }

    for name, passed in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print("\nUnique citations:", len(unique))

    if invalid:

        print("\nInvalid citations:")

        for citation in invalid:
            print(citation)

    return {

        "checks": checks,
        "unique_citations": unique,
        "invalid_citations": invalid,
    }


# ============================================================
# AUDIT 3: SECTION 87(2)(d) WORDING
# ============================================================

def audit_section_87_d(answer):

    print("\n" + "=" * 70)
    print("AUDIT 3: SECTION 87(2)(d) WORDING")
    print("=" * 70)

    subsection_lines = find_subsection_bullet(
        answer,
        "Section 87(2)(d)"
    )

    subsection_text = "\n".join(
        subsection_lines
    )

    # Accept natural-language formulations that preserve
    # the statutory qualification.

    patterns = [

        r"prescription drug"
        r".{0,100}"
        r"not prescribed by a medical practitioner",

        r"prescription drug"
        r".{0,100}"
        r"had not been prescribed by a medical practitioner",

        r"drug"
        r".{0,100}"
        r"not prescribed by a medical practitioner",
    ]

    passed = any(
        re.search(
            pattern,
            subsection_text,
            re.IGNORECASE
        )
        for pattern in patterns
    )

    print(
        "Prescription-drug qualification:",
        "PASS" if passed else "FAIL"
    )

    return {

        "section_87_2_d_qualification": (
            "PASS" if passed else "FAIL"
        ),

        "matching_bullet": subsection_lines,
    }


# ============================================================
# AUDIT 4: SECTION 84 AND 85 CITATION COVERAGE
# ============================================================

def audit_sections_84_85(answer, evidence_ids):

    print("\n" + "=" * 70)
    print("AUDIT 4: SECTION 84 AND 85 CITATION COVERAGE")
    print("=" * 70)

    required = {

        "Section 84": (
            "5. Manufacturer Liability",
            "CPA_2019_S084",
        ),

        "Section 85": (
            "6. Product Service Provider Liability",
            "CPA_2019_S085",
        ),
    }

    results = []

    for name, (heading, expected_id) in required.items():

        section_text = extract_heading_section(
            answer,
            heading
        )

        citations = sorted(
            set(extract_citations(section_text))
        )

        if not section_text:

            status = "SECTION_NOT_FOUND"

        elif expected_id not in evidence_ids:

            status = "EXPECTED_ID_NOT_IN_EVIDENCE"

        elif expected_id not in citations:

            status = "MISSING_SECTION_CITATION"

        else:

            status = "PASS"

        results.append({

            "section": name,
            "expected_id": expected_id,
            "found_ids": citations,
            "status": status,
        })

        print(
            f"{name}: {status} | "
            f"Expected: {expected_id} | "
            f"Found: {citations}"
        )

    return results


# ============================================================
# AUDIT 5: SECTION 2 DEFINITION CITATION COVERAGE
# ============================================================

def audit_section_2_definitions(answer, evidence_ids):

    print("\n" + "=" * 70)
    print("AUDIT 5: SECTION 2 DEFINITION CITATION COVERAGE")
    print("=" * 70)

    required = {

        "Section 2(6)": [
            "CPA_2019_S002_D006_C01",
            "CPA_2019_S002_D006_C02",
            "CPA_2019_S002_D006_C03",
        ],

        "Section 2(10)": [
            "CPA_2019_S002_D010_C01",
        ],

        "Section 2(22)": [
            "CPA_2019_S002_D022_C01",
        ],

        "Section 2(34)": [
            "CPA_2019_S002_D034_C01",
        ],

        "Section 2(35)": [
            "CPA_2019_S002_D035_C01",
        ],
    }

    results = []

    for label, acceptable_ids in required.items():

        label_pattern = re.escape(label)

        lines = [
            line
            for line in answer.splitlines()
            if re.search(
                label_pattern,
                line,
                re.IGNORECASE
            )
        ]

        relevant_ids = sorted({
            citation
            for line in lines
            for citation in extract_citations(line)
        })

        expected_present = any(
            citation in relevant_ids
            for citation in acceptable_ids
        )

        expected_in_evidence = any(
            citation in evidence_ids
            for citation in acceptable_ids
        )

        if not lines:

            status = "DEFINITION_REFERENCE_NOT_FOUND"

        elif not expected_in_evidence:

            status = "EXPECTED_EVIDENCE_NOT_SUPPLIED"

        elif not expected_present:

            status = "MISSING_DEFINITION_CITATION"

        else:

            status = "PASS"

        results.append({

            "definition": label,
            "acceptable_ids": acceptable_ids,
            "found_ids": relevant_ids,
            "status": status,
        })

        print(
            f"{label}: {status} | "
            f"Found: {relevant_ids}"
        )

    return results


# ============================================================
# AUDIT 6: SECTION 87 EXAMPLE RISK
# ============================================================

def audit_section_87_example(answer):

    print("\n" + "=" * 70)
    print("AUDIT 6: SECTION 87 EXAMPLE REVIEW")
    print("=" * 70)

    lines = answer.splitlines()

    example_lines = []

    inside_examples = False

    for line in lines:

        if re.search(
            r"10\.\s*Practical Examples",
            line,
            re.IGNORECASE
        ):

            inside_examples = True

        if inside_examples:
            example_lines.append(line)

    example_text = "\n".join(example_lines)

    risky_patterns = [

        r"ignored the warning label",

        r"ignored the instructions",

        r"no action can be brought against them",

        r"automatically establishes misuse",
    ]

    findings = []

    for pattern in risky_patterns:

        if re.search(
            pattern,
            example_text,
            re.IGNORECASE
        ):

            findings.append(pattern)

    if findings:

        status = "MANUAL_REVIEW_REQUIRED"

    else:

        status = "NO_FLAGGED_PHRASES"

    print("Status:", status)

    for finding in findings:
        print("Flagged wording:", finding)

    return {

        "status": status,
        "flagged_phrases": findings,
        "example_text": example_text,
    }


# ============================================================
# MAIN
# ============================================================

def main():

    result, answer, evidence_ids = load_result()

    print("=" * 70)
    print("GROUNDED GENERATION V6.2 — CORRECTED AUDIT")
    print("=" * 70)

    print("Input:", INPUT_PATH)
    print("Evidence IDs:", len(evidence_ids))

    subsection_audit = audit_subsections(
        answer,
        evidence_ids
    )

    general_audit = audit_general_citations(
        answer,
        evidence_ids
    )

    section_87_audit = audit_section_87_d(
        answer
    )

    sections_84_85_audit = audit_sections_84_85(
        answer,
        evidence_ids
    )

    definitions_audit = audit_section_2_definitions(
        answer,
        evidence_ids
    )

    example_audit = audit_section_87_example(
        answer
    )

    all_subsections_pass = (
        subsection_audit["summary"]["passed"] == 25
    )

    all_general_pass = all(
        general_audit["checks"].values()
    )

    section_87_pass = (
        section_87_audit[
            "section_87_2_d_qualification"
        ] == "PASS"
    )

    sections_84_85_pass = all(
        x["status"] == "PASS"
        for x in sections_84_85_audit
    )

    definitions_pass = all(
        x["status"] == "PASS"
        for x in definitions_audit
    )

    overall_checks = {

        "All 25 subsection mappings pass":
            all_subsections_pass,

        "General citation integrity":
            all_general_pass,

        "Section 87(2)(d) qualification":
            section_87_pass,

        "Section 84 and 85 citation coverage":
            sections_84_85_pass,

        "Section 2 definition citation coverage":
            definitions_pass,

        "Section 87 example requires no manual review":
            example_audit["status"] == "NO_FLAGGED_PHRASES",
    }

    print("\n" + "=" * 70)
    print("OVERALL AUDIT SUMMARY")
    print("=" * 70)

    for name, passed in overall_checks.items():

        print(
            f"{name}: "
            f"{'PASS' if passed else 'REVIEW REQUIRED'}"
        )

    audit_output = {

        "audit_version": "v6_2_corrected_audit",

        "input_file": str(INPUT_PATH),

        "model": result.get("model"),

        "evidence_count": result.get("evidence_count"),

        "subsection_audit": subsection_audit,

        "general_citation_audit": general_audit,

        "section_87_2_d_audit": section_87_audit,

        "sections_84_85_audit": sections_84_85_audit,

        "section_2_definition_audit": definitions_audit,

        "section_87_example_audit": example_audit,

        "overall_checks": overall_checks,

        "overall_status": (
            "STRUCTURAL_PASS_SUBJECT_TO_LEGAL_REVIEW"
            if all(overall_checks.values())
            else "PARTIAL_PASS_REVIEW_REQUIRED"
        ),

        "important_limitation": (
            "This audit checks structure, citation presence, "
            "citation mapping, and selected wording. It does "
            "not independently establish that every legal "
            "statement accurately reflects the statute."
        ),
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            audit_output,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\nAudit saved:")
    print(OUTPUT_PATH)

    print("\nFinal status:")
    print(audit_output["overall_status"])


if __name__ == "__main__":
    main()