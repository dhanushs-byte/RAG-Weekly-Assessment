import re

def estimate_tokens(text):
    # Dependency-free approximation; conservative for English prose.
    return max(1, len(re.findall(r"\w+|[^\w\s]", text)))

def fit_context(chunks, budget=1800):
    selected, used = [], 0
    for chunk in chunks:
        formatted = f'[Source: {chunk["source"]}, Page {chunk["page"]}] {chunk["text"]}'
        cost = estimate_tokens(formatted)
        if used + cost <= budget:
            selected.append(chunk)
            used += cost
    return selected
