import re

CITATION_RE = re.compile(r"\[Source:\s*([^,\]]+),\s*Page\s*(\d+)\]")

def format_context(chunks):
    return "\n\n".join(
        f'[Source: {c["source"]}, Page {c["page"]}] {c["text"]}' for c in chunks
    )

def extract_citations(answer):
    return [{"source": m.group(1).strip(), "page": int(m.group(2))}
            for m in CITATION_RE.finditer(answer)]

def validate_citations(answer, retrieved_chunks):
    allowed = {(c["source"], int(c["page"])) for c in retrieved_chunks}
    citations = extract_citations(answer)
    invalid = [c for c in citations if (c["source"], c["page"]) not in allowed]
    return {"citations": citations, "invalid": invalid, "valid": bool(citations) and not invalid}

def sources_from_chunks(chunks):
    seen, result = set(), []
    for c in chunks:
        key = (c["source"], int(c["page"]))
        if key not in seen:
            seen.add(key)
            result.append({"source": key[0], "page": key[1]})
    return result
