from rag_pipeline import RAGPipeline

documents = [
    "Retrieval augmented generation combines information retrieval with language generation.",
    "Vector embeddings represent text as numerical vectors.",
    "Hybrid retrieval combines lexical and semantic search.",
    "Ollama enables local language model inference.",
    "Cosine similarity measures similarity between vectors."
]

pipeline = RAGPipeline(documents)

result = pipeline.ask(
    "What is hybrid retrieval and how does it work?"
)

print("\nQUESTION:")
print(result["question"])

print("\nAI ANSWER:")
print(result["answer"])

print("\nRETRIEVED SOURCES:")
for source in result["sources"]:
    print(source)
