import json
import re
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

V64_PATH = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_4" /
    "grounded_generation_result_v6_4.json"
)

V641_PATH = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_4_1" /
    "grounded_generation_result_v6_4_1.json"
)

OUTPUT_DIR = (
    ROOT / "data" / "knowledge_base" / "evaluation" /
    "grounded_generation_v6_4_2"
)

OUTPUT_PATH = (
    OUTPUT_DIR / "grounded_generation_result_v6_4_2.json"
)


# ============================================================
# LOAD PREVIOUS RESULTS
# ============================================================

def load_json(path):

    if not path.exists():
        raise FileNotFoundError(
            f"Required previous result not found: {path}"
        )

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_previous_results():

    print("Loading original V6.4 result...")

    v64 = load_json(V64_PATH)

    print("Loading V6.4.1 supplementary result...")

    v641 = load_json(V641_PATH)

    return v64, v641


# ============================================================
# CITATION UTILITIES
# ============================================================

def extract_citations(text):

    return re.findall(
        r"\[([A-Z0-9_]+)\]",
        text
    )


# ============================================================
# REMOVE OLD EXAMPLE SECTIONS
# ============================================================

def remove_heading_section(text, heading_pattern):

    lines = text.splitlines()

    output = []
    removing = False

    for line in lines:

        if re.match(
            heading_pattern,
            line.strip(),
            re.IGNORECASE
        ):
            removing = True
            continue

        if removing:

            if re.match(r"^#{1,6}\s+", line.strip()):
                removing = False
                output.append(line)

            continue

        output.append(line)

    return "\n".join(output).strip()


def clean_stage_a(answer):

    return remove_heading_section(
        answer,
        r"^#{1,6}\s*7\.\s*Practical Examples"
    )


def clean_stage_b(answer):

    return remove_heading_section(
        answer,
        r"^#{1,6}\s*4\.\s*Practical Examples"
    )


# ============================================================
# CORRECT SUPPLEMENTARY EXAMPLES
# ============================================================

def correct_supplement(supplement):

    corrected = supplement

    # Section 86(b): avoid claiming automatic liability.
    old_86 = (
        "Under Section 86(b), the seller remains liable "
        "because their modification was a direct cause of "
        "the injury, regardless of whether they exercised "
        "control over the original design or manufacturing process."
    )

    new_86 = (
        "This illustrates the condition under Section 86(b): "
        "the seller's alteration or modification must be a "
        "substantial factor in causing the harm. Whether the "
        "seller is liable in a particular case depends on "
        "the applicable facts and legal requirements."
    )

    if old_86 not in corrected:
        raise ValueError(
            "Could not locate the original Section 86(b) "
            "wording. Manual review required."
        )

    corrected = corrected.replace(
        old_86,
        new_86,
        1
    )

    # Section 87(1): remove the unsupported broad statement.
    old_87 = (
        "This exception applies regardless of whether the seller "
        "provided adequate warnings, as the statutory bar is "
        "triggered by the condition of the product at the moment "
        "of injury."
    )

    new_87 = (
        "The example illustrates the misuse, alteration or "
        "modification condition specified in Section 87(1). "
        "Its application depends on the circumstances at the "
        "time the harm occurred."
    )

    if old_87 not in corrected:
        raise ValueError(
            "Could not locate the original Section 87(1) "
            "wording. Manual review required."
        )

    corrected = corrected.replace(
        old_87,
        new_87,
        1
    )

    return corrected


# ============================================================
# BUILD FINAL ANSWER
# ============================================================

def build_combined_answer(v64, v641):

    stage_a = clean_stage_a(
        v64["stage_a"]["answer"]
    )

    stage_b = clean_stage_b(
        v64["stage_b"]["answer"]
    )

    supplement = correct_supplement(
        v641["supplementary_generation"]["answer"]
    )

    combined = (
        stage_a
        + "\n\n"
        + supplement
        + "\n\n"
        + stage_b
    )

    return {
        "stage_a": stage_a,
        "stage_b": stage_b,
        "supplement": supplement,
        "combined": combined,
    }


# ============================================================
# SUBSECTION AUDIT CONFIGURATION
# ============================================================

EXPECTED_SUBSECTIONS = {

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
# FIND SECTION BLOCKS
# ============================================================

def section_block(text, label):

    lines = text.splitlines()

    start = None

    label_pattern = re.compile(
        r"^\s*(?:[-*]\s*)?\**\s*"
        + re.escape(label)
        + r"\s*\**\s*:?\s*$",
        re.IGNORECASE
    )

    for i, line in enumerate(lines):

        if label_pattern.match(line):
            start = i
            break

        if re.search(
            r"\b" + re.escape(label) + r"\b",
            line,
            re.IGNORECASE
        ):
            start = i
            break

    if start is None:
        return ""

    block = []

    for i in range(start, len(lines)):

        if i > start:

            current = lines[i].strip()

            if re.match(r"^#{1,6}\s+", current):
                break

            if re.match(
                r"^\s*(?:[-*]\s*)?\**\s*"
                r"Section\s+\d+",
                current,
                re.IGNORECASE
            ):
                break

        block.append(lines[i])

    return "\n".join(block)


def audit_subsections(answer):

    results = {}

    for label, expected_id in EXPECTED_SUBSECTIONS.items():

        block = section_block(answer, label)

        citations = extract_citations(block)

        passed = expected_id in citations

        results[label] = {

            "status": "PASS" if passed else "FAIL",

            "expected_citation": expected_id,

            "found_citations": citations,

            "section_text_found": bool(block),
        }

    return results


# ============================================================
# BUILD COMPLETE EVIDENCE ID SET
# ============================================================

def build_valid_evidence_ids(v64, v641):

    original_ids = set(
        v64.get("evidence_ids", [])
    )

    supplementary_ids = set(
        v641.get("evidence_ids", [])
    )

    valid_ids = original_ids | supplementary_ids

    if len(original_ids) != 28:
        raise ValueError(
            f"Expected 28 original evidence IDs, "
            f"found {len(original_ids)}."
        )

    if len(supplementary_ids) != 6:
        raise ValueError(
            f"Expected 6 supplementary evidence IDs, "
            f"found {len(supplementary_ids)}."
        )

    missing_from_original = supplementary_ids - original_ids

    if missing_from_original:
        raise ValueError(
            "Supplementary evidence IDs missing from "
            f"original evidence set: {sorted(missing_from_original)}"
        )

    print("\nEvidence ID verification:")
    print("Original evidence IDs:", len(original_ids))
    print("Supplementary evidence IDs:", len(supplementary_ids))
    print("Already included in original:", len(
        supplementary_ids & original_ids
    ))
    print("Combined unique evidence IDs:", len(valid_ids))

    return {
        "original_ids": original_ids,
        "supplementary_ids": supplementary_ids,
        "valid_ids": valid_ids,
    }
# ============================================================
# COMPLETE STRUCTURAL AUDIT
# ============================================================

def run_audit(answer, supplement, evidence_sets):

    original_ids = evidence_sets["original_ids"]
    supplementary_ids = evidence_sets["supplementary_ids"]
    valid_ids = evidence_sets["valid_ids"]

    citations = set(
        extract_citations(answer)
    )

    invalid_citations = sorted(
        citations - valid_ids
    )

    checks = {

        # 1
        "All citations refer to supplied evidence":
            len(invalid_citations) == 0,

        # 2-7
        "Section 82 explanation and citation":
            "CPA_2019_S082" in extract_citations(supplement),

        "Section 83 explanation and citation":
            "CPA_2019_S083" in extract_citations(supplement),

        "Section 86(b) corrected example citation":
            "CPA_2019_S086__V2EMB01" in extract_citations(supplement),

        "Section 87(1) example citation":
            "CPA_2019_S087__V2EMB01" in extract_citations(supplement),

        "Section 87(3) example citation":
            "CPA_2019_S087__V2EMB02" in extract_citations(supplement),

        # 8-9
        "Old Stage A examples removed":
            "Illustration 1: Ordinary Defective-Goods Complaint"
            not in answer,

        "Old Stage B examples removed":
            "Illustration 1: Service provider liability under Section 85"
            not in answer,

        # 10-15
        "Section 87(2)(d) drug qualification preserved":
            "not been prescribed by a medical practitioner"
            in answer.lower(),

        "Section 39 restrictive trade practice preserved":
            bool(re.search(
                r"Section\s+39\s*\(\s*1\s*\)\s*\(\s*g\s*\)"
                r".{0,500}restrictive trade practice",
                answer,
                re.IGNORECASE | re.DOTALL
            )),

        "Section 39 minimum 25 percent preserved":
            (
                "twenty-five per cent" in answer.lower()
                or "25 per cent" in answer.lower()
                or "25%" in answer
            ),

        "Section 85 conscious withholding preserved":
            "conscious withholding" in answer.lower(),

        "Section 86(d) enforcement condition preserved":
            bool(re.search(
                r"Section\s+86\s*\(\s*d\s*\)"
                r".{0,600}enforced",
                answer,
                re.IGNORECASE | re.DOTALL
            )),

        "Section 87 warning-label caution preserved":
            "ignoring a warning label automatically"
            not in answer.lower(),
    }

    subsection_results = audit_subsections(answer)

    for label, result in subsection_results.items():

        checks[f"{label} citation"] = (
            result["status"] == "PASS"
        )

    passed = sum(checks.values())

    print("\n" + "=" * 70)
    print("V6.4.2 FINAL STRUCTURAL AUDIT")
    print("=" * 70)

    for name, result in checks.items():

        print(
            f"{name}: "
            f"{'PASS' if result else 'FAIL'}"
        )

    print("\nSubsection citation audit:")

    for label, result in subsection_results.items():

        print(
            f"{label}: {result['status']} "
            f"{result['found_citations']}"
        )

    print("\nOriginal evidence IDs:", len(original_ids))
    print("Supplementary evidence IDs:", len(supplementary_ids))
    print("Combined unique evidence IDs:", len(valid_ids))

    print("\nInvalid citations:", invalid_citations)

    return {

        "checks": checks,

        "passed": passed,

        "total": len(checks),

        "subsection_results": subsection_results,

        "invalid_citations": invalid_citations,

        "original_evidence_count": len(original_ids),

        "supplementary_evidence_count": len(supplementary_ids),

        "combined_unique_evidence_count": len(valid_ids),

        "verdict": (
            "STRUCTURAL_PASS_REVIEW_REQUIRED"
            if passed == len(checks)
            else "REVIEW_REQUIRED"
        ),
    }


# ============================================================
# SAVE RESULT
# ============================================================

def save_result(
    v64,
    v641,
    generated,
    evidence_sets,
    audit,
):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    result = {

        "version": "grounded_generation_v6_4_2",

        "model": "qwen3.5:4b",

        "generation_method": "preserved_two_stage_plus_corrected_supplement",

        "previous_versions": [
            "grounded_generation_v6_4",
            "grounded_generation_v6_4_1",
        ],

        "generation_performed": False,

        "stage_a": generated["stage_a"],

        "stage_b": generated["stage_b"],

        "supplementary_generation": generated["supplement"],

        "combined_answer": generated["combined"],

        "evidence_ids": {

            "original_v6_4": sorted(
                evidence_sets["original_ids"]
            ),

            "supplementary_v6_4_1": sorted(
                evidence_sets["supplementary_ids"]
            ),

            "combined_unique": sorted(
                evidence_sets["valid_ids"]
            ),
        },

        "audit": audit,

        "limitations": [

            "No new LLM generation was performed.",

            "Citation validation checks whether IDs belong "
            "to the supplied evidence set.",

            "Citation presence does not prove that the cited "
            "text supports the associated claim.",

            "Legal content still requires source-level review.",

            "This remains an experimental local RAG evaluation.",

        ],
    }

    with open(
        OUTPUT_PATH,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False
        )

    print("\nSaved:", OUTPUT_PATH)


# ============================================================
# MAIN
# ============================================================

def main():

    v64, v641 = load_previous_results()

    evidence_sets = build_valid_evidence_ids(
        v64,
        v641
    )

    generated = build_combined_answer(
        v64,
        v641
    )

    audit = run_audit(
        generated["combined"],
        generated["supplement"],
        evidence_sets
    )

    save_result(
        v64,
        v641,
        generated,
        evidence_sets,
        audit
    )

    print("\n" + "=" * 70)
    print("V6.4.2 COMPLETE")
    print("=" * 70)

    print("New LLM generation: NO")

    print("Audit:", audit["passed"], "/", audit["total"])

    print("Verdict:", audit["verdict"])


if __name__ == "__main__":
    main()