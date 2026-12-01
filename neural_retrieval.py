from sentence_transformers import SentenceTransformer


class NeuralRetrievalEngine:
    def __init__(self, documents, model_name="all-MiniLM-L6-v2"):
        if not documents:
            raise ValueError("Documents cannot be empty")

        self.documents = list(documents)
        self.model = SentenceTransformer(model_name)
        self.embeddings = self.model.encode(
            self.documents,
            normalize_embeddings=True
        )

    def search(self, query, top_k=3):
        if top_k < 1:
            raise ValueError("top_k must be positive")

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        scores = self.embeddings @ query_embedding
        indices = scores.argsort()[::-1][:top_k]

        return [
            {
                "document": self.documents[i],
                "score": float(scores[i])
            }
            for i in indices
        ]
