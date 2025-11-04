import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import squareform
import matplotlib.pyplot as plt


class StockClusterer:
    def __init__(self, similarity_matrix):
        self.similarity = similarity_matrix
        self.tickers = list(similarity_matrix.index)
        self.distance_matrix = None
        self.linkage_matrix = None
        self.clusters = None

    def prepare_distance_matrix(self):
        distance_df = 1 - self.similarity
        distance_condensed = squareform(distance_df.values)
        self.distance_matrix = distance_condensed
        return distance_condensed

    def perform_clustering(self, method='average', n_clusters=10):
        if self.distance_matrix is None:
            self.prepare_distance_matrix()
        self.linkage_matrix = linkage(self.distance_matrix, method=method)
        cluster_labels = fcluster(self.linkage_matrix, n_clusters, criterion='maxclust')
        self.clusters = {ticker: int(cluster_id) for ticker, cluster_id in zip(self.tickers, cluster_labels)}
        return self.clusters

    def visualize_dendrogram(self, figsize=(12, 6), truncate_mode=None):
        if self.linkage_matrix is None:
            self.prepare_distance_matrix()
            self.perform_clustering()
        plt.figure(figsize=figsize)
        dendrogram(self.linkage_matrix, labels=self.tickers, leaf_font_size=8, truncate_mode=truncate_mode)
        plt.title('Hierarchical Clustering')
        plt.xlabel('Ticker')
        plt.ylabel('Distance')
        plt.tight_layout()
        return plt

    def get_cluster_summary(self):
        cluster_df = pd.DataFrame({'ticker': self.tickers, 'cluster': [self.clusters[t] for t in self.tickers]})
        summary = cluster_df.groupby('cluster').agg({'ticker': lambda x: list(x), 'cluster': 'size'}).rename(columns={'cluster': 'cluster_size'})
        return summary

