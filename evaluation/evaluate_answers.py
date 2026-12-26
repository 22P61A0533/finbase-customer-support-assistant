
from evaluation.test_dataset import EVALUATION_DATASET
from src.response_generator import generate_answer

def check_abstention(answer):
    """
    Check whether the assistant correctly says
    that the documents do not contain the answer.
    """

    abstention_phrases = [
        "no information",
        "does not contain",
        "do not contain",
        "not available in the provided evidence",
        "cannot confirm",
        "cannot determine",
        "not specified in the documents",
        "not explained in the provided evidence",
        "could not be found",
        "could not find"
    ]

    answer_lower = answer.lower()

    return any(
        phrase in answer_lower
        for phrase in abstention_phrases
    )

def evaluate_answers():

    print("\n" + "=" * 65)
    print("FINBASE ANSWER GENERATION EVALUATION")
    print("=" * 65)

    total_tests = len(EVALUATION_DATASET)

    answerable_tests = 0
    answerable_passes = 0

    abstention_tests = 0
    abstention_passes = 0

    failed_tests = 0
    api_errors = 0

    total_keywords = 0
    matched_keywords_count = 0

    citation_passes = 0

    for test in EVALUATION_DATASET:

        question = test["question"]
        expected_keywords = test["expected_keywords"]
        expected_behavior = test["expected_behavior"]

        print("\n" + "-" * 65)
        print(f"Test ID: {test['id']}")
        print(f"Category: {test['category']}")
        print(f"Question: {question}")
        print(f"Expected behavior: {expected_behavior}")

        try:

            result = generate_answer(question)

            answer = result.get("answer", "")
            sources = result.get("sources", [])

            print("\nGENERATED ANSWER:")
            print(answer)

            print("\nCITED SOURCES:")

            if sources:
                for source in sources:
                    print(
                        f"- {source['document']}, "
                        f"Page {source['page']}"
                    )
            else:
                print("No sources returned.")

            citation_passed = len(sources) > 0

            if expected_behavior == "answerable":

                answerable_tests += 1

                matched_keywords = [
                    keyword
                    for keyword in expected_keywords
                    if keyword.lower() in answer.lower()
                ]

                missing_keywords = [
                    keyword
                    for keyword in expected_keywords
                    if keyword.lower() not in answer.lower()
                ]

                total_keywords += len(expected_keywords)
                matched_keywords_count += len(matched_keywords)

                answer_passed = (
                    len(matched_keywords) == len(expected_keywords)
                )

                overall_passed = (
                    answer_passed and citation_passed
                )

                if overall_passed:
                    answerable_passes += 1
                    status = "PASS"
                else:
                    failed_tests += 1
                    status = "FAIL"

                print("\nEXPECTED KEYWORDS:", expected_keywords)
                print("MATCHED KEYWORDS:", matched_keywords)
                print("MISSING KEYWORDS:", missing_keywords)

                print(
                    "Keyword check:",
                    "PASS" if answer_passed else "FAIL"
                )

                print(
                    "Citation check:",
                    "PASS" if citation_passed else "FAIL"
                )

                if citation_passed:
                    citation_passes += 1

            elif expected_behavior == "abstain":

                abstention_tests += 1

                abstention_passed = check_abstention(answer)

                if abstention_passed:
                    abstention_passes += 1
                    status = "PASS"
                else:
                    failed_tests += 1
                    status = "FAIL"

                print(
                    "\nAbstention check:",
                    "PASS" if abstention_passed else "FAIL"
                )

                print(
                    "Citation check: NOT REQUIRED "
                    "(correct abstention does not need a citation)"
                )

            else:

                failed_tests += 1
                status = "FAIL"

                print(
                    "\nERROR: Unknown expected behavior:",
                    expected_behavior
                )

            print("Overall status:", status)

        except Exception as error:

            failed_tests += 1
            api_errors += 1

            print("\nERROR:", str(error))
            print("Overall status: ERROR")

    # Calculate evaluation metrics.

    answerable_accuracy = (
        answerable_passes / answerable_tests * 100
        if answerable_tests else 0
    )

    abstention_accuracy = (
        abstention_passes / abstention_tests * 100
        if abstention_tests else 0
    )

    keyword_coverage = (
        matched_keywords_count / total_keywords * 100
        if total_keywords else 0
    )

    citation_rate = (
        citation_passes / answerable_tests * 100
        if answerable_tests else 0
    )

    overall_success_rate = (
        (answerable_passes + abstention_passes)
        / total_tests * 100
        if total_tests else 0
    )

    # Print final summary.

    print("\n" + "=" * 65)
    print("ANSWER EVALUATION SUMMARY")
    print("=" * 65)

    print("Total tests:", total_tests)

    print("\nANSWERABLE QUESTIONS")
    print("Total:", answerable_tests)
    print("Passed:", answerable_passes)
    print(f"Answerable accuracy: {answerable_accuracy:.2f}%")

    print("\nUNSUPPORTED QUESTIONS")
    print("Total:", abstention_tests)
    print("Passed:", abstention_passes)
    print(f"Abstention accuracy: {abstention_accuracy:.2f}%")

    print("\nOVERALL METRICS")
    print("Failed:", failed_tests)
    print("API errors:", api_errors)
    print(f"Keyword coverage: {keyword_coverage:.2f}%")
    print(f"Citation availability (answerable only): {citation_rate:.2f}%")
    print(f"Overall success rate: {overall_success_rate:.2f}%")

    print("\nAnswer evaluation completed.")

if __name__ == "__main__":
    evaluate_answers()