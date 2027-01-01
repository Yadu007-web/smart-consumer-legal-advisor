import json
from pathlib import Path

file = Path(
    "data/knowledge_base/chunks/"
    "cdrc_rules_2020_chunks_refined.json"
)

records = json.loads(file.read_text(encoding="utf-8"))

rule10 = next(
    r for r in records
    if r["chunk_id"] == "CDRC_2020_R010_C01"
)

old = "District 12 Commission"
new = "District Commission"

if old not in rule10["text"]:
    raise ValueError(
        "Expected page-number artefact not found. "
        "No changes made."
    )

rule10["text"] = rule10["text"].replace(old, new)

if "District 12 Commission" in rule10["text"]:
    raise ValueError("Correction failed.")

if "District Commission" not in rule10["text"]:
    raise ValueError("District Commission text missing.")

file.write_text(
    json.dumps(records, ensure_ascii=False, indent=2),
    encoding="utf-8"
)

print("=" * 65)
print("TARGETED EXTRACTION CORRECTION")
print("=" * 65)
print("\nCorrected Rule 10:")
print(rule10["text"])

definition_g = next(
    r for r in records
    if r["chunk_id"] == "CDRC_2020_R002_DG_G"
)

print("\nRule 2(g) continuation check:")
print("Contains Act, 1980:", "Act, 1980" in definition_g["text"])
print("Contains 40 of 1980:", "40 of 1980" in definition_g["text"])

rule14 = next(
    r for r in records
    if r["chunk_id"] == "CDRC_2020_R014_C03"
)

print("\nRule 14(3) page artefact check:")
print("Ends with legal text:", rule14["text"].strip().endswith("memorandum."))

print("\nTARGETED CORRECTION COMPLETE")
