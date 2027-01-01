import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

FILES = {
    "candidate_v4": (
        ROOT / "data" / "knowledge_base" / "chunks"
        / "generalqa_candidate" / "generalqa_chunks_candidate_v4.json"
    ),
    "master_kb": (
        ROOT / "data" / "knowledge_base" / "chunks"
        / "all_legal_chunks_rule_8_cdrc_integrated.json"
    ),
}


def inspect(path, name):
    print("\n" + "=" * 75)
    print(name.upper())
    print("=" * 75)

    if not path.exists():
        print("FILE NOT FOUND:", path)
        return

    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    print("Top-level type:", type(data).__name__)

    if isinstance(data, dict):
        print("Top-level keys:", list(data.keys()))

        for key, value in data.items():
            print(f"\nKEY: {key}")
            print("Type:", type(value).__name__)

            if isinstance(value, list):
                print("Count:", len(value))

                if value:
                    print("First entry:")
                    print(json.dumps(
                        value[0],
                        indent=2,
                        ensure_ascii=False
                    )[:7000])

            elif isinstance(value, dict):
                print(json.dumps(
                    value,
                    indent=2,
                    ensure_ascii=False
                )[:3000])

    elif isinstance(data, list):
        print("Entry count:", len(data))

        if data:
            print("\nFirst entry:")
            print(json.dumps(
                data[0],
                indent=2,
                ensure_ascii=False
            )[:7000])


def main():
    for name, path in FILES.items():
        inspect(path, name)

    print("\nINSPECTION COMPLETE")


if __name__ == "__main__":
    main()