from retrieval import RetrievalEngine

documents = [
    "Machine learning enables predictive analytics.",
    "Retrieval augmented generation retrieves relevant context.",
    "FastAPI supports high performance Python APIs."
]

engine = RetrievalEngine(documents)

for result in engine.search("retrieval generation"):
    print(result)
