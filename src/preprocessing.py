
import json
import re
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "extracted_pages.jsonl"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "cleaned_pages.jsonl"
)


def clean_text(text):
    """
    Clean formatting issues while preserving
    important financial and policy information.
    """

    # Normalize different line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Replace repeated spaces and tabs with one space
    text = re.sub(r"[ \t]+", " ", text)

    # Remove spaces around line breaks
    text = re.sub(r" *\n *", "\n", text)

    # Reduce excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Replace common currency placeholder when clear
    text = text.replace("■", "₹")

    return text.strip()


def preprocess_documents():

    if not INPUT_FILE.exists():
        print("ERROR: Extracted PDF data not found.")
        print("Run: python -m src.data_loader")
        return

    total_records = 0
    cleaned_records = 0
    empty_records = 0

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open("r", encoding="utf-8") as source:
        with OUTPUT_FILE.open("w", encoding="utf-8") as destination:

            for line in source:

                total_records += 1

                try:
                    record = json.loads(line)

                    original_text = record.get("text", "")
                    cleaned = clean_text(original_text)

                    if not cleaned:
                        empty_records += 1
                        continue

                    # Preserve source metadata
                    record["text"] = cleaned

                    destination.write(
                        json.dumps(record, ensure_ascii=False) + "\n"
                    )

                    cleaned_records += 1

                except json.JSONDecodeError:
                    print(
                        f"Warning: Invalid JSON at record "
                        f"{total_records}"
                    )

    print("\n" + "=" * 50)
    print("DOCUMENT PREPROCESSING REPORT")
    print("=" * 50)

    print(f"Records read       : {total_records}")
    print(f"Records cleaned    : {cleaned_records}")
    print(f"Empty records      : {empty_records}")

    print(f"\nCleaned data saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    preprocess_documents()
