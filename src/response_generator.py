
import re

from src.hybrid_retrieval import retrieve_hybrid
from src.llm import create_gemini_client


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

GEMINI_MODEL = "gemini-3.5-flash-lite"

TOP_K = 10
CANDIDATE_K = 40


# --------------------------------------------------
# STEP 1: BUILD CONTEXT WITH EVIDENCE IDs
# --------------------------------------------------

def build_context(retrieved_chunks):

    context_parts = []
    evidence_map = {}

    for index, chunk in enumerate(retrieved_chunks, start=1):

        evidence_id = f"E{index}"

        document_name = chunk.get(
            "document_name",
            "Unknown document"
        )

        page_number = chunk.get(
            "page_number",
            "Unknown page"
        )

        chunk_id = chunk.get(
            "chunk_id",
            "Unknown chunk"
        )

        text = chunk.get("text", "")

        is_faq = chunk.get("is_faq", False)

        evidence_type = (
            "FAQ EVIDENCE"
            if is_faq
            else "MAIN POLICY / DOCUMENT EVIDENCE"
        )

        evidence_section = (
            f"[{evidence_id}]\n"
            f"Evidence type: {evidence_type}\n"
            f"Document: {document_name}\n"
            f"Page: {page_number}\n"
            f"Chunk ID: {chunk_id}\n"
            f"Text:\n{text}\n"
        )

        context_parts.append(evidence_section)

        evidence_map[evidence_id] = chunk

    context = "\n\n".join(context_parts)

    return context, evidence_map


# --------------------------------------------------
# STEP 2: EXTRACT CITED EVIDENCE IDs
# --------------------------------------------------

def extract_cited_evidence_ids(answer, evidence_map):

    cited_ids = []

    citation_groups = re.findall(
        r"\[([^\]]+)\]",
        answer
    )

    for group in citation_groups:

        evidence_ids = re.findall(
            r"\bE(\d+)\b",
            group
        )

        for number in evidence_ids:

            evidence_id = f"E{number}"

            if (
                evidence_id in evidence_map
                and evidence_id not in cited_ids
            ):
                cited_ids.append(evidence_id)

    return cited_ids


# --------------------------------------------------
# STEP 3: PREPARE CITED SOURCES
# --------------------------------------------------

def prepare_sources(evidence_map, answer):

    cited_ids = extract_cited_evidence_ids(
        answer,
        evidence_map
    )

    sources = []
    seen_sources = set()

    for evidence_id in cited_ids:

        chunk = evidence_map[evidence_id]

        document_name = chunk.get(
            "document_name",
            "Unknown document"
        )

        page_number = chunk.get(
            "page_number",
            "Unknown page"
        )

        source_key = (document_name, page_number)

        if source_key in seen_sources:
            continue

        seen_sources.add(source_key)

        sources.append({
            "document": document_name,
            "page": page_number
        })

    return sources


# --------------------------------------------------
# STEP 4: GENERATE CUSTOMER ANSWER
# --------------------------------------------------

def generate_answer(question, top_k=TOP_K):

    print("\nSearching FinBase policy documents...")

    retrieved_chunks = retrieve_hybrid(
        question=question,
        top_k=top_k,
        candidate_k=CANDIDATE_K
    )

    if not retrieved_chunks:

        return {
            "answer": (
                "I could not find relevant information "
                "in the available FinBase documents."
            ),
            "sources": []
        }

    # Display retrieved evidence.

    print("\n" + "=" * 60)
    print("RETRIEVED EVIDENCE DEBUG")
    print("=" * 60)

    for index, chunk in enumerate(retrieved_chunks, start=1):

        print(f"\nEvidence {index}")

        print("Document:", chunk.get("document_name"))
        print("Page:", chunk.get("page_number"))
        print("Chunk ID:", chunk.get("chunk_id"))
        print("FAQ:", chunk.get("is_faq", False))
        print("Text:", chunk.get("text", ""))

    # Build evidence context.

    context, evidence_map = build_context(retrieved_chunks)

    # Connect to Gemini.

    print("\nConnecting to Gemini...")

    client = create_gemini_client()

    prompt = f"""
You are FinBase's customer support assistant.

Answer the customer's question using ONLY the evidence
provided below.

CUSTOMER QUESTION:
{question}

AVAILABLE EVIDENCE:
{context}

STRICT INSTRUCTIONS:

1. Use only the supplied evidence.
2. Do not invent facts, fees, conditions, or figures.
3. Cite every important factual statement.
4. Use evidence IDs exactly like [E1], [E2], [E3].
5. You may group multiple IDs like [E1, E2].
6. Never invent evidence IDs.
7. Read the complete evidence before answering.
8. Answer the exact question asked. Avoid unrelated details.

EVIDENCE PRIORITY:

9. Give priority to an FAQ that directly matches the
   customer's question and identifies the same product,
   service, account, or transaction.

10. Use general policy evidence as supporting context.
11. Do not treat missing information in a policy section
    as proof that a directly matching FAQ is incorrect.
12. Do not describe a missing policy detail as a
    contradiction when the FAQ explicitly provides it.

CONFLICT HANDLING:

13. If two sources explicitly state different values or
    conditions for the same product and same situation,
    explain both statements separately.

14. Do not invent which source is authoritative.
15. If the documents do not establish which condition
    should be followed, clearly say so.

ANSWER FORMAT:

- Start with the direct answer whenever the evidence
  supports one.
- Explain relevant conditions briefly.
- Mention a genuine document conflict only when one
  actually exists.
- Include evidence citations beside factual statements.
- Do not force sections such as Main Policy, FAQ,
  or Document Discrepancy when they are unnecessary.

If the evidence does not answer the question, clearly
state that the information could not be found.

Return a clear, concise, customer-friendly answer.
Do not create a separate source list.
Put evidence IDs directly in the answer.
"""

    print("\nGenerating answer...")

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt
    )

    if not response.text:
        raise ValueError(
            "Gemini returned an empty response."
        )

    answer = response.text.strip()

    sources = prepare_sources(
        evidence_map=evidence_map,
        answer=answer
    )

    if not sources:

        print(
            "\nWarning: Gemini did not provide any "
            "valid evidence citations."
        )

    return {
        "answer": answer,
        "sources": sources
    }


# --------------------------------------------------
# STEP 5: TEST RESPONSE GENERATOR
# --------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("FINBASE CUSTOMER SUPPORT ASSISTANT")
    print("=" * 60)

    question = (
        "What is the foreign currency markup fee "
        "on the FinBase Metal card?"
    )

    print("\nCustomer question:", question)

    result = generate_answer(question)

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)

    print(result["answer"])

    print("\n" + "=" * 60)
    print("CITED SOURCES")
    print("=" * 60)

    if result["sources"]:

        for source in result["sources"]:

            print(
                f"- {source['document']}, "
                f"Page {source['page']}"
            )

    else:

        print("No valid evidence citations were generated.")

    print("\nResponse generation completed.")


if __name__ == "__main__":
    main()
