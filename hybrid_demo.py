from hybrid_retrieval import HybridRetrievalEngine

documents = [
    "Artificial intelligence is transforming healthcare.",
    "Python is used for software development.",
    "Doctors use machine learning to diagnose diseases.",
    "Financial markets depend on economic conditions.",
    "Deep learning enables medical image analysis."
]

engine = HybridRetrievalEngine(documents)

query = "How is AI used in medicine?"

print("Query:", query)
print("Hybrid search results:")

for result in engine.search(query, top_k=3):
    print(result)
