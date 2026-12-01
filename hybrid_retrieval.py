from retrieval import RetrievalEngine
from neural_retrieval import NeuralRetrievalEngine


class HybridRetrievalEngine:
    def __init__(self, documents, rank_constant=60):
        if not documents:
            raise ValueError("Documents cannot be empty")

        if rank_constant <= 0:
            raise ValueError("Rank constant must be positive")

        self.documents = list(dict.fromkeys(documents))
        self.lexical = RetrievalEngine(self.documents)
        self.neural = NeuralRetrievalEngine(self.documents)
        self.rank_constant = rank_constant

    def search(self, query, top_k=3):
        if top_k < 1:
            raise ValueError("top_k must be positive")

        if not query.strip():
            raise ValueError("Query cannot be empty")

        candidates = min(len(self.documents), max(top_k * 3, 10))

        lexical_results = self.lexical.search(query, candidates)
        neural_results = self.neural.search(query, candidates)

        scores = {}

        for results in (lexical_results, neural_results):
            for rank, result in enumerate(results, start=1):
                document = result["document"]

                scores[document] = (
                    scores.get(document, 0.0)
                    + 1.0 / (self.rank_constant + rank)
                )

        ranked = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        return [
            {"document": document, "score": score}
            for document, score in ranked[:top_k]
        ]
