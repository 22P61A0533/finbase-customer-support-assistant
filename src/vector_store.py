
import json
import numpy as np
import chromadb

from pathlib import Path


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_FOLDER = PROJECT_ROOT / "data" / "processed"

EMBEDDINGS_FILE = PROCESSED_FOLDER / "embeddings.npy"

METADATA_FILE = PROCESSED_FOLDER / "embedding_metadata.jsonl"

VECTOR_DB_FOLDER = PROJECT_ROOT / "vector_db"


# ChromaDB collection name
COLLECTION_NAME = "finbase_financial_documents"


def create_vector_database():

    if not EMBEDDINGS_FILE.exists():
        print("ERROR: Embeddings file not found.")
        print("Run: python -m src.embeddings")
        return

    if not METADATA_FILE.exists():
        print("ERROR: Embedding metadata not found.")
        return

    # Load saved embeddings
    embeddings = np.load(EMBEDDINGS_FILE)

    # Load metadata records
    metadata_records = []

    with METADATA_FILE.open("r", encoding="utf-8") as file:

        for line in file:
            if line.strip():
                metadata_records.append(json.loads(line))

    if len(embeddings) != len(metadata_records):
        print("ERROR: Embedding and metadata counts do not match.")
        return

    # Create persistent ChromaDB client
    VECTOR_DB_FOLDER.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_FOLDER)
    )

    # Create or retrieve collection
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    # Prepare records
    ids = [record["chunk_id"] for record in metadata_records]

    documents = [
        record["text"] for record in metadata_records
    ]

    metadatas = [
        {
            "document_name": record["document_name"],
            "document_id": record["document_id"],
            "page_number": record["page_number"],
            "chunk_number": record["chunk_number"]
        }
        for record in metadata_records
    ]

    # Add only records that are not already stored
    existing_ids = set()

    for start in range(0, len(ids), 100):
        result = collection.get(
            ids=ids[start:start + 100],
            include=[]
        )
        existing_ids.update(result["ids"])

    new_records = [
        index for index, chunk_id in enumerate(ids)
        if chunk_id not in existing_ids
    ]

    # Store records in batches
    batch_size = 100

    for start in range(0, len(new_records), batch_size):

        batch_indices = new_records[start:start + batch_size]

        collection.add(
            ids=[ids[i] for i in batch_indices],
            embeddings=[
                embeddings[i].tolist() for i in batch_indices
            ],
            documents=[
                documents[i] for i in batch_indices
            ],
            metadatas=[
                metadatas[i] for i in batch_indices
            ]
        )

    # Display database report
    print("\n" + "=" * 50)
    print("CHROMADB STORAGE REPORT")
    print("=" * 50)

    print(f"Total source chunks : {len(ids)}")
    print(f"New records added   : {len(new_records)}")
    print(f"Records in database : {collection.count()}")
    print(f"Collection name     : {COLLECTION_NAME}")
    print(f"Database location   : {VECTOR_DB_FOLDER}")

    print("\nVector database created successfully!")


if __name__ == "__main__":
    create_vector_database()
