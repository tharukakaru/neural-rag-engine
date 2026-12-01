from fastapi import FastAPI
from pydantic import BaseModel, Field
from retrieval import RetrievalEngine

app = FastAPI(
    title="Neural RAG Engine",
    description="Document retrieval and relevance ranking API",
    version="0.1.0"
)

class SearchRequest(BaseModel):
    documents: list[str] = Field(min_length=1)
    query: str = Field(min_length=1)
    top_k: int = Field(default=3, ge=1, le=100)

@app.get("/")
def root():
    return {"service": "Neural RAG Engine", "status": "online"}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.post("/search")
def search(request: SearchRequest):
    engine = RetrievalEngine(request.documents)
    return {"results": engine.search(request.query, request.top_k)}
