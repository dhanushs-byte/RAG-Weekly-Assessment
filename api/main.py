from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from knowledge_assistant.config import API_KEY
from knowledge_assistant.qa import KnowledgeAssistant

app = FastAPI(title="Week 7 Policy Q&A Assistant", version="1.0.0")

class AskRequest(BaseModel):
    question: str = Field(min_length=3)
    k: int = Field(default=4, ge=1, le=20)
    department: str | None = None
    year: int | None = None

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/ask")
def ask(payload: AskRequest, x_api_key: str | None = Header(default=None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    try:
        result = KnowledgeAssistant().answer(
            payload.question, k=payload.k,
            department=payload.department, year=payload.year
        )
        if not result["retrieved"] and result["answer"].startswith("I don't have"):
            return {"answer": result["answer"], "sources": []}
        return {"answer": result["answer"], "sources": result["sources"],
                "citation_validation": result["citation_validation"]}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
