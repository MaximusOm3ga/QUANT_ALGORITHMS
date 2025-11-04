import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform


class SimilarityComputer:
    def __init__(self, price_data_dict, embeddings_dict):
        self.price_data = price_data_dict
        self.embeddings = embeddings_dict
        self.tickers = list(embeddings_dict.keys())

    def compute_correlation_matrix(self):
        returns_dict = {}
        for ticker in self.tickers:
            prices = self.price_data[ticker]["Close"]
            returns = np.log(prices / prices.shift(1)).dropna()
            returns_dict[ticker] = returns
        min_date = max(r.index.min() for r in returns_dict.values())
        max_date = min(r.index.max() for r in returns_dict.values())
        returns_df = pd.DataFrame({ticker: returns_dict[ticker].loc[min_date:max_date] for ticker in self.tickers})
        corr_matrix = returns_df.corr(method="pearson")
        return corr_matrix

    def compute_dtw_distance_matrix(self, sample_size=None):
        try:
            from dtaidistance import dtw
        except Exception:
            raise
        normalized_series = []
        tickers_used = []
        for ticker in self.tickers:
            prices = self.price_data[ticker]["Close"].values
            if len(prices) < 50:
                continue
            norm_prices = (prices - prices.min()) / (prices.max() - prices.min())
            normalized_series.append(norm_prices.astype(np.double))
            tickers_used.append(ticker)
        if sample_size and sample_size < len(normalized_series):
            import numpy as _np
            indices = _np.random.choice(len(normalized_series), sample_size, replace=False)
            normalized_series = [normalized_series[i] for i in indices]
            tickers_used = [tickers_used[i] for i in indices]
        dtw_distances = dtw.distance_matrix_fast(normalized_series)
        dtw_matrix = pd.DataFrame(dtw_distances, index=tickers_used, columns=tickers_used)
        return dtw_matrix

    def compute_embedding_similarity(self, metric='cosine'):
        embedding_matrix = np.array([self.embeddings[t] for t in self.tickers])
        distances = pdist(embedding_matrix, metric=metric)
        distance_matrix = squareform(distances)
        if metric == 'cosine':
            similarity = 1 - distance_matrix
        else:
            similarity = 1 / (1 + distance_matrix)
        sim_df = pd.DataFrame(similarity, index=self.tickers, columns=self.tickers)
        return sim_df

    def compute_composite_similarity(self, corr_df, emb_sim_df, weights=(0.5, 0.5)):
        common_tickers = list(set(corr_df.index) & set(emb_sim_df.index))
        corr_sub = corr_df.loc[common_tickers, common_tickers]
        emb_sub = emb_sim_df.loc[common_tickers, common_tickers]
        corr_norm = (corr_sub + 1) / 2
        emb_norm = emb_sub / emb_sub.max().max()
        composite = (weights[0] * corr_norm + weights[1] * emb_norm)
        return composite
