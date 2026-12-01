from neural_retrieval import NeuralRetrievalEngine

documents = [
    "Artificial intelligence is transforming healthcare.",
    "Python is widely used for software development.",
    "Neural networks learn patterns from data.",
    "Financial markets depend on economic conditions.",
    "Doctors use machine learning to diagnose diseases."
]

engine = NeuralRetrievalEngine(documents)

query = "How is AI used in medicine?"

print("Query:", query)

for result in engine.search(query, top_k=2):
    print(result)
