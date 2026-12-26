
import json
from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "cleaned_pages.jsonl"
)

OUTPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
)


# Chunking configuration
CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200


def split_text_into_chunks(text):
    """
    Split text into chunks of approximately CHUNK_SIZE
    characters, with overlapping content.
    """

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + CHUNK_SIZE, text_length)

        # Avoid cutting a word in the middle
        if end < text_length:
            space_position = text.rfind(" ", start, end)

            if space_position > start:
                end = space_position

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Move forward while retaining overlapping text
        if end >= text_length:
            break

        next_start = max(end - CHUNK_OVERLAP, start + 1)

        start = next_start

    return chunks


def create_document_chunks():

    if not INPUT_FILE.exists():
        print("ERROR: Cleaned data not found.")
        print("Run: python -m src.preprocessing")
        return

    total_pages = 0
    total_chunks = 0

    document_chunk_counts = {}

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with INPUT_FILE.open("r", encoding="utf-8") as source:

        with OUTPUT_FILE.open("w", encoding="utf-8") as destination:

            for line in source:

                try:
                    record = json.loads(line)

                    text = record.get("text", "")

                    if not text.strip():
                        continue

                    total_pages += 1

                    page_chunks = split_text_into_chunks(text)

                    document_name = record["document_name"]

                    document_chunk_counts.setdefault(
                        document_name, 0
                    )

                    for index, chunk_text in enumerate(
                        page_chunks, start=1
                    ):

                        total_chunks += 1

                        document_chunk_counts[document_name] += 1

                        chunk_record = {
                            "chunk_id": f"chunk_{total_chunks:05d}",
                            "document_name": document_name,
                            "document_id": record["document_id"],
                            "page_number": record["page_number"],
                            "chunk_number": index,
                            "text": chunk_text
                        }

                        destination.write(
                            json.dumps(
                                chunk_record,
                                ensure_ascii=False
                            ) + "\n"
                        )

                except (json.JSONDecodeError, KeyError) as error:
                    print(f"Warning: Skipping invalid record: {error}")

    # Display chunking report
    print("\n" + "=" * 50)
    print("DOCUMENT CHUNKING REPORT")
    print("=" * 50)

    print(f"Pages processed : {total_pages}")
    print(f"Total chunks    : {total_chunks}")

    print("\nChunks per document:")

    for document, count in document_chunk_counts.items():
        print(f"{document}: {count}")

    print(f"\nChunks saved to:\n{OUTPUT_FILE}")


if __name__ == "__main__":
    create_document_chunks()
