
from functools import lru_cache
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

VECTOR_DB_FOLDER = PROJECT_ROOT / "vector_db"

# Configuration
COLLECTION_NAME = "finbase_financial_documents"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

@lru_cache(maxsize=1)
def load_embedding_model():
    """
    Load the embedding model once and reuse it.
    """

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model ready.")

    return model

@lru_cache(maxsize=1)
def load_vector_collection():
    """
    Connect to the existing persistent ChromaDB collection.
    """

    if not VECTOR_DB_FOLDER.exists():
        raise FileNotFoundError(
            "Vector database not found. "
            "Run: python -m src.vector_store"
        )

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_FOLDER)
    )

    try:
        collection = client.get_collection(
            name=COLLECTION_NAME
        )

    except Exception as error:
        raise RuntimeError(
            "FinBase document collection not found. "
            "Run: python -m src.vector_store"
        ) from error

    return collection

def retrieve_relevant_chunks(question, top_k=5):
    """
    Retrieve the most relevant document chunks
    for a customer question.
    """

    question = question.strip()

    if not question:
        raise ValueError("Please enter a question.")

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    model = load_embedding_model()

    collection = load_vector_collection()

    if collection.count() == 0:
        return []

    # Convert customer question into an embedding
    question_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[
            question_embedding.tolist()
        ],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_chunks = []

    # Extract search results
    for index in range(len(results["ids"][0])):

        chunk = {
            "chunk_id": results["ids"][0][index],
            "text": results["documents"][0][index],
            "document_name": results["metadatas"][0][index][
                "document_name"
            ],
            "document_id": results["metadatas"][0][index][
                "document_id"
            ],
            "page_number": results["metadatas"][0][index][
                "page_number"
            ],
            "chunk_number": results["metadatas"][0][index][
                "chunk_number"
            ],
            "cosine_distance": results["distances"][0][index]
        }

        retrieved_chunks.append(chunk)

    return retrieved_chunks

def main():

    print("\n" + "=" * 55)
    print("FINBASE DOCUMENT RETRIEVAL TEST")
    print("=" * 55)

    question = "What is the minimum SIP investment amount?"

    print(f"\nCustomer question: {question}")

    results = retrieve_relevant_chunks(
        question=question,
        top_k=5
    )

    print(f"\nRetrieved chunks: {len(results)}")

    for rank, chunk in enumerate(results, start=1):

        print("\n" + "-" * 55)

        print(f"Result number : {rank}")
        print(f"Chunk ID      : {chunk['chunk_id']}")
        print(f"Document      : {chunk['document_name']}")
        print(f"Page number   : {chunk['page_number']}")
        print(
            f"Cosine distance: "
            f"{chunk['cosine_distance']:.4f}"
        )

        print("\nRetrieved text:")
        print(chunk["text"][:700])

if __name__ == "__main__":
    main()