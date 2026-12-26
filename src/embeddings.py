
import json
import numpy as np

from pathlib import Path
from sentence_transformers import SentenceTransformer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
)

OUTPUT_FOLDER = PROJECT_ROOT / "data" / "processed"

EMBEDDINGS_FILE = OUTPUT_FOLDER / "embeddings.npy"

METADATA_FILE = OUTPUT_FOLDER / "embedding_metadata.jsonl"


# Embedding model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def generate_embeddings():

    if not INPUT_FILE.exists():
        print("ERROR: Chunk file not found.")
        print("Run: python -m src.chunking")
        return

    # Load document chunks
    chunks = []

    with INPUT_FILE.open("r", encoding="utf-8") as file:

        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        print("ERROR: No document chunks found.")
        return

    print(f"Loaded {len(chunks)} document chunks.")

    # Load the embedding model
    print("\nLoading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded successfully.")

    # Extract text from chunks
    texts = [chunk["text"] for chunk in chunks]

    # Generate numerical embeddings
    print("\nGenerating embeddings...")

    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # Save embeddings
    OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

    np.save(EMBEDDINGS_FILE, embeddings)

    # Save corresponding metadata
    with METADATA_FILE.open("w", encoding="utf-8") as file:

        for chunk in chunks:

            metadata = {
                "chunk_id": chunk["chunk_id"],
                "document_name": chunk["document_name"],
                "document_id": chunk["document_id"],
                "page_number": chunk["page_number"],
                "chunk_number": chunk["chunk_number"],
                "text": chunk["text"]
            }

            file.write(
                json.dumps(metadata, ensure_ascii=False) + "\n"
            )

    # Display report
    print("\n" + "=" * 50)
    print("EMBEDDING GENERATION REPORT")
    print("=" * 50)

    print(f"Total chunks       : {len(chunks)}")
    print(f"Embedding shape    : {embeddings.shape}")
    print(f"Vector dimensions  : {embeddings.shape[1]}")
    print(f"Embeddings saved   : {EMBEDDINGS_FILE}")
    print(f"Metadata saved     : {METADATA_FILE}")

    print("\nEmbedding generation completed successfully!")


if __name__ == "__main__":
    generate_embeddings()
