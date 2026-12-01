from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RetrievalEngine:
    def __init__(self, documents):
        if not documents:
            raise ValueError("Documents cannot be empty")

        self.documents = documents
        self.vectorizer = TfidfVectorizer()
        self.index = self.vectorizer.fit_transform(documents)

    def search(self, query, top_k=3):
        if top_k < 1:
            raise ValueError("top_k must be positive")

        vector = self.vectorizer.transform([query])
        scores = cosine_similarity(vector, self.index)[0]
        indices = scores.argsort()[::-1][:top_k]

        return [
            {
                "document": self.documents[i],
                "score": float(scores[i])
            }
            for i in indices
            if scores[i] > 0
        ]
