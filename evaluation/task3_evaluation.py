
from knowledge_assistant.qa import KnowledgeAssistant
from knowledge_assistant.generation import FALLBACK

QUESTIONS = [
    ("How many casual leaves do employees receive?",
     "leave_policy.txt", True),

    ("Can casual leave be carried forward?",
     "leave_policy.txt", True),

    ("What is the attendance policy?",
     "attendance_policy.txt", True),

    ("What is the remote work policy?",
     "remote_work_policy.txt", True),

    ("How are reimbursements submitted?",
     "reimbursement_policy.txt", True),

    ("Who approves business travel?",
     "travel_policy.txt", True),

    ("What are password requirements?",
     "information_security.txt", True),

    ("What benefits are available?",
     "employee_benefits.txt", True),

    ("How are employees evaluated?",
     "performance_policy.txt", True),

    ("Who won the football world cup?",
     None, False),
]


if __name__ == "__main__":

    assistant = KnowledgeAssistant()

    versions = ["basic", "context", "strict"]

    for version in versions:

        print(f"\nPROMPT VERSION: {version}")

        correct = 0
        failures = 0

        for question, expected_source, answerable in QUESTIONS:

            result = assistant.answer(
                question,
                prompt_version=version
            )

            answer = result["answer"]

            actual_sources = [
                source["source"]
                for source in result["sources"]
            ]

            if answerable:
                passed = (
                    answer != FALLBACK
                    and expected_source in actual_sources
                )
            else:
                passed = answer == FALLBACK

            if passed:
                correct += 1
            else:
                failures += 1

            print(f"\nQuestion: {question}")
            print(f"Answer: {answer}")
            print(f"Expected source: {expected_source}")
            print(f"Actual sources: {actual_sources}")
            print(f"Result: {'PASS' if passed else 'FAIL'}")

        print("\nSUMMARY")
        print(f"Correct: {correct}/10")
        print(f"Failed: {failures}/10")

    print("\nIMPORTANT:")
    print("This is an answer/source matching evaluation.")
    print("It is not a complete semantic hallucination or faithfulness metric.")
