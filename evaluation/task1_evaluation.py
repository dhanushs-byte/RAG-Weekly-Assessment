from knowledge_assistant.qa import KnowledgeAssistant

ANSWERABLE = [
    "How many casual leaves do employees receive?",
    "Can unused casual leave be carried forward?",
    "What is the attendance policy?",
    "What are the rules for remote work?",
    "How can employees claim reimbursement?",
    "What is the travel approval process?",
]
UNANSWERABLE = [
    "Who won the football world cup?",
    "What is the CEO's home address?",
    "What is the company's stock price?",
    "Which country will host the next Olympics?",
]

if __name__ == "__main__":
    assistant = KnowledgeAssistant()
    for k in (2, 5, 10):
        print(f"\n===== k={k} =====")
        for q in ANSWERABLE + UNANSWERABLE:
            result = assistant.answer(q, k=k)
            print(f"Q: {q}\nA: {result['answer']}\n")
