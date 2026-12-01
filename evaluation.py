from time import perf_counter
from statistics import mean


class RetrievalEvaluator:
    def evaluate(self, engine, dataset, top_k=3):
        if not dataset or top_k < 1:
            raise ValueError("Invalid dataset or top_k")

        recalls = []
        precisions = []
        reciprocal_ranks = []
        latencies = []

        for sample in dataset:
            relevant = set(sample["relevant"])

            if not relevant:
                raise ValueError("Relevant documents required")

            start = perf_counter()
            results = engine.search(sample["query"], top_k)
            latencies.append((perf_counter() - start) * 1000)

            retrieved = [item["document"] for item in results]
            hits = len(set(retrieved) & relevant)

            recalls.append(hits / len(relevant))
            precisions.append(hits / top_k)

            rank = next(
                (i for i, doc in enumerate(retrieved, 1)
                 if doc in relevant),
                None
            )

            reciprocal_ranks.append(1 / rank if rank else 0)

        return {
            "queries": len(dataset),
            "top_k": top_k,
            "recall_at_k": round(mean(recalls), 4),
            "precision_at_k": round(mean(precisions), 4),
            "mrr": round(mean(reciprocal_ranks), 4),
            "avg_latency_ms": round(mean(latencies), 2)
        }
