
import json
from pathlib import Path

from pypdf import PdfReader


# 1. Find the main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 2. Define input and output folders
RAW_DATA_FOLDER = PROJECT_ROOT / "data" / "raw"
PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"

# 3. Output file for extracted PDF text
OUTPUT_FILE = PROCESSED_FOLDER / "extracted_pages.jsonl"


def extract_text_from_pdfs():
    """
    Extract text from every PDF, page by page,
    and save the results with document metadata.
    """

    # Create processed folder if it does not exist
    PROCESSED_FOLDER.mkdir(parents=True, exist_ok=True)

    # Find all PDF files
    pdf_files = sorted(RAW_DATA_FOLDER.glob("*.pdf"))

    if not pdf_files:
        print("ERROR: No PDF files found in data/raw/.")
        return

    print(f"Found {len(pdf_files)} PDF file(s).")

    total_pages = 0
    successful_pages = 0
    empty_pages = 0
    failed_files = 0

    # Open output file for writing
    with OUTPUT_FILE.open("w", encoding="utf-8") as output:

        # Process each PDF
        for pdf_path in pdf_files:

            print(f"\nProcessing: {pdf_path.name}")

            try:
                reader = PdfReader(str(pdf_path))

                # Extract every page separately
                for page_number, page in enumerate(reader.pages, start=1):

                    total_pages += 1

                    try:
                        text = page.extract_text() or ""
                        text = text.strip()

                        if not text:
                            empty_pages += 1
                            print(
                                f"  Warning: Page {page_number} "
                                "has no extractable text."
                            )
                            continue

                        # Store text and source information
                        record = {
                            "document_name": pdf_path.name,
                            "document_id": pdf_path.stem,
                            "page_number": page_number,
                            "text": text
                        }

                        output.write(
                            json.dumps(record, ensure_ascii=False) + "\n"
                        )

                        successful_pages += 1

                    except Exception as error:
                        print(
                            f"  Could not extract page {page_number}: "
                            f"{error}"
                        )

            except Exception as error:
                failed_files += 1
                print(f"  ERROR reading {pdf_path.name}: {error}")

    # Display final extraction report
    print("\n" + "=" * 50)
    print("PDF TEXT EXTRACTION REPORT")
    print("=" * 50)

    print(f"PDF files found       : {len(pdf_files)}")
    print(f"Pages processed       : {total_pages}")
    print(f"Pages with text       : {successful_pages}")
    print(f"Pages without text    : {empty_pages}")
    print(f"Files with errors     : {failed_files}")

    print(f"\nExtracted data saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    extract_text_from_pdfs()
