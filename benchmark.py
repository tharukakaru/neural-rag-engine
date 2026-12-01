import json

from retrieval import RetrievalEngine
from neural_retrieval import NeuralRetrievalEngine
from hybrid_retrieval import HybridRetrievalEngine
from evaluation import RetrievalEvaluator

documents = [
    "Artificial intelligence improves healthcare diagnostics.",
    "Python is a programming language.",
    "Hybrid retrieval combines lexical and semantic search.",
    "Financial markets respond to economic conditions.",
    "Doctors use machine learning to diagnose diseases.",
    "Ollama provides local language model inference.",
    "Vector embeddings represent semantic meaning.",
    "FastAPI is a Python web framework."
]

dataset = [
    {
        "query": "How is AI used in medicine?",
        "relevant": [documents[0], documents[4]]
    },
    {
        "query": "How does hybrid search work?",
        "relevant": [documents[2]]
    },
    {
        "query": "How can I run language models locally?",
        "relevant": [documents[5]]
    },
    {
        "query": "Which framework provides Python APIs?",
        "relevant": [documents[7]]
    }
]

engines = {
    "TF-IDF": RetrievalEngine(documents),
    "Neural": NeuralRetrievalEngine(documents),
    "Hybrid": HybridRetrievalEngine(documents)
}

evaluator = RetrievalEvaluator()
report = {}

for name, engine in engines.items():
    report[name] = evaluator.evaluate(engine, dataset)

print(json.dumps(report, indent=2))

with open("benchmark_results.json", "w") as file:
    json.dump(report, file, indent=2)
