import numpy as np


class MilvusStockDatabase:
    def __init__(self):
        self.mode = "in_memory"
        self._data = []

    def create_collection(self, collection_name="stocks", embedding_dim=256):
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        return True

    def insert_stocks(self, collection_name, stocks_data):
        for s in stocks_data:
            record = {
                "ticker": s.get("ticker"),
                "company_name": s.get("company_name"),
                "sector": s.get("sector"),
                "embedding": np.asarray(s.get("embedding"), dtype=float),
            }
            self._data.append(record)
        return len(stocks_data)

    def _cosine_sim(self, a, b):
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        denom = (np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    def search_similar_stocks(self, collection_name, query_embedding, limit=10, sector_filter=None):
        query = np.asarray(query_embedding, dtype=float)
        results = []
        for rec in self._data:
            if sector_filter and rec.get("sector") != sector_filter:
                continue
            sim = self._cosine_sim(query, rec["embedding"])
            results.append({"ticker": rec["ticker"], "company_name": rec["company_name"], "sector": rec.get("sector"), "distance": sim})
        results = sorted(results, key=lambda x: x["distance"], reverse=True)
        return results[:limit]

    def batch_search(self, collection_name, query_tickers, embeddings_dict, limit=10):
        out = {}
        for t in query_tickers:
            emb = embeddings_dict[t]
            out[t] = self.search_similar_stocks(collection_name, emb, limit=limit)
        return out

