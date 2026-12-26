
import json
import re
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

VECTOR_DB_FOLDER = PROJECT_ROOT / "vector_db"

METADATA_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "embedding_metadata.jsonl"
)

COLLECTION_NAME = "finbase_financial_documents"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

RRF_K = 60
POLICY_WEIGHT = 3.0
FAQ_WEIGHT = 3.0

MAX_BM25_RANK = 10
MAX_SEMANTIC_RANK = 5

STOP_WORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "do", "does", "did", "what", "which", "who",
    "when", "where", "why", "how", "can", "could",
    "would", "should", "will", "may", "might",
    "i", "we", "you", "they", "he", "she", "it",
    "my", "our", "your", "their", "this", "that",
    "these", "those", "to", "of", "in", "on",
    "at", "for", "from", "with", "by", "and",
    "or", "but", "about", "under", "over",
    "finbase", "offer", "offers", "provide",
    "provides", "available"
}


def tokenize(text):
    return re.findall(r"[a-z0-9₹]+", text.lower())


def normalize_text(text):

    text = re.sub(
        r"\[Reference[^\]]*\]",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"\(\s*Wealth product query\s+\d+\s*\)",
        "",
        text,
        flags=re.IGNORECASE
    )

    text = re.sub(
        r"[^a-z0-9₹]+",
        " ",
        text.lower()
    )

    return " ".join(text.split())


def is_faq_chunk(chunk):

    return bool(
        re.search(
            r"\bQ\d{3}\s*:",
            chunk.get("text", ""),
            flags=re.IGNORECASE
        )
    )


def extract_faq_entries(chunk):

    text = chunk.get("text", "")

    raw_entries = re.findall(
        r"\bQ\d{3}\s*:\s*(.*?)"
        r"(?=\bQ\d{3}\s*:|Instrument Category:|$)",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    entries = []

    for raw_entry in raw_entries:

        raw_entry = re.sub(
            r"\[Reference[^\]]*\]",
            "",
            raw_entry,
            flags=re.IGNORECASE
        )

        raw_entry = re.sub(
            r"\(\s*Wealth product query\s+\d+\s*\)",
            "",
            raw_entry,
            flags=re.IGNORECASE
        )

        lines = [
            line.strip()
            for line in raw_entry.splitlines()
            if line.strip()
        ]

        if not lines:
            continue

        question = lines[0]
        answer = " ".join(lines[1:])

        normalized_question = normalize_text(question)
        normalized_answer = normalize_text(answer)

        if not normalized_question:
            continue

        entries.append({
            "question": question,
            "answer": answer,
            "normalized_question": normalized_question,
            "normalized_answer": normalized_answer
        })

    return entries


def get_meaningful_tokens(text):

    return {
        token
        for token in tokenize(text)
        if token not in STOP_WORDS and len(token) > 1
    }


def is_faq_relevant(query, faq_question):

    query_tokens = get_meaningful_tokens(query)
    faq_tokens = get_meaningful_tokens(faq_question)

    if not query_tokens or not faq_tokens:
        return False

    common_tokens = query_tokens.intersection(faq_tokens)

    # Require at least two matching meaningful terms.
    if len(common_tokens) < 2:
        return False

    # Require at least 50% of query terms to match.
    query_coverage = len(common_tokens) / len(query_tokens)

    return query_coverage >= 0.50


def is_faq_answer_relevant(query, faq_answer):

    query_tokens = get_meaningful_tokens(query)
    answer_tokens = get_meaningful_tokens(faq_answer)

    if not query_tokens or not answer_tokens:
        return False

    common_tokens = query_tokens.intersection(answer_tokens)

    # Require at least two matching meaningful terms.
    if len(common_tokens) < 2:
        return False

    # Answer fallback requires at least 80% query coverage.
    query_coverage = len(common_tokens) / len(query_tokens)

    return query_coverage >= 0.80


def are_faq_duplicates(first, second):

    first_question = first["normalized_question"]
    second_question = second["normalized_question"]

    first_answer = first["normalized_answer"]
    second_answer = second["normalized_answer"]

    if not first_question or not second_question:
        return False

    if not first_answer or not second_answer:
        return False

    question_similarity = SequenceMatcher(
        None,
        first_question,
        second_question
    ).ratio()

    if question_similarity < 0.85:
        return False

    shorter_answer = min(
        first_answer,
        second_answer,
        key=len
    )

    longer_answer = max(
        first_answer,
        second_answer,
        key=len
    )

    if len(shorter_answer) >= 40:

        if longer_answer.startswith(shorter_answer):
            return True

        if shorter_answer in longer_answer:
            return True

    answer_similarity = SequenceMatcher(
        None,
        first_answer,
        second_answer
    ).ratio()

    return answer_similarity >= 0.85


@lru_cache(maxsize=1)
def load_embedding_model():

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model ready.")

    return model


@lru_cache(maxsize=1)
def load_chunks():

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    chunks = []

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            if line.strip():
                chunks.append(json.loads(line))

    if not chunks:
        raise ValueError("No document chunks were found.")

    return chunks


@lru_cache(maxsize=1)
def load_bm25():

    chunks = load_chunks()

    tokenized_corpus = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    return BM25Okapi(tokenized_corpus)


@lru_cache(maxsize=1)
def load_vector_collection():

    if not VECTOR_DB_FOLDER.exists():
        raise FileNotFoundError(
            "Vector database not found. "
            "Run: python -m src.vector_store"
        )

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_FOLDER)
    )

    return client.get_collection(name=COLLECTION_NAME)


def get_ranked_indices(scores, candidate_k):

    ranked = [
        index
        for index, score in enumerate(scores)
        if score > 0
    ]

    ranked.sort(
        key=lambda index: scores[index],
        reverse=True
    )

    return ranked[:candidate_k]


def retrieve_hybrid(
    question,
    top_k=5,
    candidate_k=40
):

    question = question.strip()

    if not question:
        raise ValueError("Please enter a question.")

    if top_k < 1 or candidate_k < 1:
        raise ValueError(
            "top_k and candidate_k must be positive."
        )

    chunks = load_chunks()
    bm25 = load_bm25()
    model = load_embedding_model()
    collection = load_vector_collection()

    if collection.count() == 0:
        return []

    chunk_map = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    # 1. Standard BM25 retrieval

    question_tokens = tokenize(question)

    bm25_scores = bm25.get_scores(question_tokens)

    bm25_indices = get_ranked_indices(
        bm25_scores,
        candidate_k
    )

    bm25_ranks = {}
    bm25_score_map = {}

    for rank, index in enumerate(bm25_indices, start=1):

        chunk_id = chunks[index]["chunk_id"]

        bm25_ranks[chunk_id] = rank

        bm25_score_map[chunk_id] = float(
            bm25_scores[index]
        )

    # 2. Policy-only BM25 retrieval

    policy_indices = [
        index
        for index, chunk in enumerate(chunks)
        if not is_faq_chunk(chunk)
        and bm25_scores[index] > 0
    ]

    policy_indices.sort(
        key=lambda index: bm25_scores[index],
        reverse=True
    )

    policy_indices = policy_indices[:candidate_k]

    policy_ranks = {}

    for rank, index in enumerate(policy_indices, start=1):

        chunk_id = chunks[index]["chunk_id"]

        policy_ranks[chunk_id] = rank

    # 3. FAQ-only BM25 retrieval

    faq_indices = [
        index
        for index, chunk in enumerate(chunks)
        if is_faq_chunk(chunk)
        and bm25_scores[index] > 0
    ]

    faq_indices.sort(
        key=lambda index: bm25_scores[index],
        reverse=True
    )

    faq_indices = faq_indices[:candidate_k]

    faq_ranks = {}

    for rank, index in enumerate(faq_indices, start=1):

        chunk_id = chunks[index]["chunk_id"]

        faq_ranks[chunk_id] = rank

    # 4. Semantic vector retrieval

    question_embedding = model.encode(
        question,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    semantic_results = collection.query(
        query_embeddings=[question_embedding.tolist()],
        n_results=min(candidate_k, collection.count()),
        include=["documents", "metadatas", "distances"]
    )

    semantic_ranks = {}
    semantic_distances = {}

    for rank, chunk_id in enumerate(
        semantic_results["ids"][0],
        start=1
    ):

        semantic_ranks[chunk_id] = rank

        semantic_distances[chunk_id] = float(
            semantic_results["distances"][0][rank - 1]
        )

    # 5. Reciprocal Rank Fusion

    fused_scores = defaultdict(float)

    for chunk_id, rank in bm25_ranks.items():

        fused_scores[chunk_id] += (
            1 / (RRF_K + rank)
        )

    for chunk_id, rank in semantic_ranks.items():

        fused_scores[chunk_id] += (
            1 / (RRF_K + rank)
        )

    for chunk_id, rank in policy_ranks.items():

        fused_scores[chunk_id] += (
            POLICY_WEIGHT / (RRF_K + rank)
        )

    for chunk_id, rank in faq_ranks.items():

        fused_scores[chunk_id] += (
            FAQ_WEIGHT / (RRF_K + rank)
        )

    # 6. Combined ranking

    ranked_ids = sorted(
        fused_scores,
        key=lambda chunk_id: fused_scores[chunk_id],
        reverse=True
    )

    # 7. Select relevant results and remove duplicate FAQs

    selected_ids = []
    selected_faq_entries = []

    def add_result(chunk_id):

        if chunk_id in selected_ids:
            return

        chunk = chunk_map[chunk_id]

        bm25_rank = bm25_ranks.get(chunk_id)
        semantic_rank = semantic_ranks.get(chunk_id)

        is_relevant = (
            (
                bm25_rank is not None
                and bm25_rank <= MAX_BM25_RANK
            )
            or
            (
                semantic_rank is not None
                and semantic_rank <= MAX_SEMANTIC_RANK
            )
        )

        if not is_relevant:
            return

        if is_faq_chunk(chunk):

            faq_entries = extract_faq_entries(chunk)

            relevant_entries = [
                entry
                for entry in faq_entries
                if (
                    is_faq_relevant(
                        question,
                        entry["question"]
                    )
                    or
                    is_faq_answer_relevant(
                        question,
                        entry["answer"]
                    )
                )
            ]

            if not relevant_entries:
                return

            new_entries = []

            for entry in relevant_entries:

                duplicate = any(
                    are_faq_duplicates(entry, previous)
                    for previous in selected_faq_entries
                )

                if not duplicate:
                    new_entries.append(entry)

            if not new_entries:
                return

            selected_faq_entries.extend(new_entries)

        selected_ids.append(chunk_id)

    for chunk_id in ranked_ids:

        if len(selected_ids) >= top_k:
            break

        add_result(chunk_id)

    # 8. Prepare final results

    retrieved_chunks = []

    for chunk_id in selected_ids:

        chunk = chunk_map[chunk_id].copy()

        chunk["rrf_score"] = fused_scores[chunk_id]

        chunk["bm25_rank"] = bm25_ranks.get(chunk_id)
        chunk["policy_rank"] = policy_ranks.get(chunk_id)
        chunk["faq_rank"] = faq_ranks.get(chunk_id)
        chunk["semantic_rank"] = semantic_ranks.get(chunk_id)

        chunk["bm25_score"] = bm25_score_map.get(chunk_id)

        chunk["cosine_distance"] = semantic_distances.get(
            chunk_id
        )

        chunk["is_faq"] = is_faq_chunk(chunk)

        retrieved_chunks.append(chunk)

    return retrieved_chunks


def main():

    print("\n" + "=" * 60)
    print("FINBASE POLICY AND FAQ HYBRID RETRIEVAL")
    print("=" * 60)

    question = (
        "What is the minimum monthly investment amount for a SIP?"
    )

    print(f"\nCustomer question: {question}")

    results = retrieve_hybrid(
        question=question,
        top_k=10,
        candidate_k=40
    )

    print("\nRETRIEVAL RESULTS")
    print("=" * 60)

    print(f"\nTotal retrieved results: {len(results)}")

    for rank, chunk in enumerate(results, start=1):

        print(f"\nResult number : {rank}")
        print(f"Chunk ID      : {chunk['chunk_id']}")
        print(f"Document      : {chunk['document_name']}")
        print(f"Page          : {chunk['page_number']}")
        print(f"FAQ chunk     : {chunk['is_faq']}")
        print(f"BM25 rank     : {chunk['bm25_rank']}")
        print(f"Policy rank   : {chunk['policy_rank']}")
        print(f"FAQ rank      : {chunk['faq_rank']}")
        print(f"Semantic rank : {chunk['semantic_rank']}")
        print(f"RRF score     : {chunk['rrf_score']:.6f}")

        print("\nRetrieved text:")
        print(chunk["text"][:600])

        print("-" * 60)


if __name__ == "__main__":
    main()
