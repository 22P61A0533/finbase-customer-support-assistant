
from evaluation.test_dataset import EVALUATION_DATASET
from src.hybrid_retrieval import retrieve_hybrid


def evaluate_retrieval():

    print("\n" + "=" * 65)
    print("FINBASE RETRIEVAL EVALUATION")
    print("=" * 65)

    total_tests = len(EVALUATION_DATASET)
    passed_tests = 0

    for test in EVALUATION_DATASET:

        question = test["question"]
        expected_keywords = test["expected_keywords"]

        print("\n" + "-" * 65)
        print(f"Test ID: {test['id']}")
        print(f"Category: {test['category']}")
        print(f"Question: {question}")

        results = retrieve_hybrid(
            question=question,
            top_k=5,
            candidate_k=40
        )

        retrieved_text = " ".join(
            result.get("text", "")
            for result in results
        ).lower()

        matched_keywords = [
            keyword
            for keyword in expected_keywords
            if keyword.lower() in retrieved_text
        ]

        passed = len(matched_keywords) > 0

        if passed:
            passed_tests += 1
            status = "PASS"
        else:
            status = "FAIL"

        print("Retrieved chunks:", len(results))
        print("Matched keywords:", matched_keywords)
        print("Status:", status)

    accuracy = (
        passed_tests / total_tests
    ) * 100

    print("\n" + "=" * 65)
    print("EVALUATION SUMMARY")
    print("=" * 65)

    print("Total tests:", total_tests)
    print("Passed:", passed_tests)
    print("Failed:", total_tests - passed_tests)
    print(f"Retrieval success rate: {accuracy:.2f}%")

    print("\nEvaluation completed.")


if __name__ == "__main__":
    evaluate_retrieval()
