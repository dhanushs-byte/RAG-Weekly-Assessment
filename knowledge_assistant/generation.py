
import re

from .config import OPENAI_API_KEY, OPENAI_MODEL
from .citations import format_context

FALLBACK = "I don't have information on that."

STOPWORDS = {
    "how", "many", "what", "when", "where", "who", "why",
    "does", "do", "is", "are", "the", "a", "an", "can",
    "be", "to", "of", "for", "in", "on", "and", "or",
    "should", "would", "could", "company", "employees",
    "employee", "tell", "me", "about", "please"
}



def normalize_word(word):
    word = word.lower().strip(".,?!:;()[]{}'\"")

    replacements = {
        "carried": "carry",
        "carries": "carry",
        "carrying": "carry",
        "leaves": "leave",
        "approved": "approve",
        "approves": "approve",
        "approval": "approve",
        "approvals": "approve",
        "policies": "policy",
        "guidelines": "policy",
        "reimbursements": "reimbursement",
        "reimbursed": "reimburse",
        "submitted": "submit",
        "submitting": "submit",
        "requirements": "requirement",
        "passwords": "password",
        "evaluated": "evaluate",
        "evaluating": "evaluate",
        "evaluation": "evaluate",
        "reviewed": "review",
        "reviews": "review",
    }

    return replacements.get(word, word)


    return replacements.get(word, word)



def keywords(text):
    words = re.findall(r"[a-zA-Z]+", text.lower())

    result = set()

    for word in words:
        normalized = normalize_word(word)

        if normalized not in STOPWORDS and len(normalized) > 2:
            result.add(normalized)

    # Expand a few policy-specific concepts.
    synonyms = {
        "password": {"security", "strong"},
        "requirement": {"strong", "security"},
        "evaluate": {"review", "performance"},
        "review": {"evaluate", "performance"},
        "reimbursement": {"expense", "claim"},
        "submit": {"claim", "receipt"},
    }

    expanded = set(result)

    for word in result:
        expanded.update(synonyms.get(word, set()))

    return expanded



def relevance_score(question, text):
    query_words = keywords(question)
    document_words = keywords(text)

    if not query_words:
        return 0.0

    overlap = query_words.intersection(document_words)

    return len(overlap) / len(query_words)


def generate_answer(question, chunks, prompt_version="strict"):

    if not chunks:
        return FALLBACK

    # Offline mode: select the most relevant sentence.
    if not OPENAI_API_KEY:

        ranked = sorted(
            chunks,
            key=lambda c: relevance_score(question, c["text"]),
            reverse=True
        )

        best = ranked[0]

        # Reject unrelated documents.
        if relevance_score(question, best["text"]) < 0.25:
            return FALLBACK

        sentences = re.split(
            r"(?<=[.!?])\s+",
            best["text"]
        )

        relevant_sentences = sorted(
            sentences,
            key=lambda sentence: relevance_score(
                question, sentence
            ),
            reverse=True
        )

        best_sentence = relevant_sentences[0].strip()

        if not best_sentence or relevance_score(
            question, best_sentence
        ) < 0.25:
            return FALLBACK

        return (
            f'{best_sentence} '
            f'[Source: {best["source"]}, Page {best["page"]}]'
        )

    # Actual LLM generation
    from openai import OpenAI

    client = OpenAI(api_key=OPENAI_API_KEY)

    if prompt_version == "basic":
        instruction = (
            "Answer the question using the provided context."
        )

    elif prompt_version == "context":
        instruction = (
            "Answer ONLY using the provided context. "
            "Do not introduce external facts."
        )

    else:
        instruction = (
            "Answer ONLY using the provided context. "
            "Cite every factual claim using "
            "[Source: filename, Page n]. "
            "If the answer is unavailable, say exactly: "
            "I don't have information on that."
        )

    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0,
        messages=[
            {
                "role": "system",
                "content": instruction
            },
            {
                "role": "user",
                "content": (
                    f"Context:\n{format_context(chunks)}"
                    f"\n\nQuestion: {question}"
                )
            }
        ]
    )

    return response.choices[0].message.content.strip()
