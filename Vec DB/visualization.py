import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE


class StockVisualization:
    def __init__(self, embeddings_dict, tickers, clusters):
        self.embeddings = embeddings_dict
        self.tickers = tickers
        self.clusters = clusters

    def plot_2d_embedding(self, method='pca', figsize=(12, 9)):
        embedding_matrix = np.array([self.embeddings[t] for t in self.tickers])
        if method == 'pca':
            reducer = PCA(n_components=2)
            reduced = reducer.fit_transform(embedding_matrix)
        else:
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            reduced = reducer.fit_transform(embedding_matrix)
        fig, ax = plt.subplots(figsize=figsize)
        unique_clusters = list(set(self.clusters.values()))
        cmap = plt.get_cmap('tab20')
        colors = cmap(np.linspace(0, 1, len(unique_clusters)))
        color_map = {c: colors[i] for i, c in enumerate(unique_clusters)}
        for ticker, (x, y) in zip(self.tickers, reduced):
            cluster = self.clusters[ticker]
            ax.scatter(x, y, c=[color_map[cluster]], s=80, alpha=0.8)
            ax.annotate(ticker, (x, y), fontsize=8, ha='center', va='center')
        ax.set_title(f'Stock Embeddings ({method.upper()})')
        return fig

    def plot_correlation_heatmap(self, similarity_matrix, figsize=(10, 8)):
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(similarity_matrix.iloc[:30, :30], cmap='RdYlGn', center=0.5, vmin=0, vmax=1, square=True, ax=ax, cbar_kws={"shrink": 0.8})
        ax.set_title('Stock Correlation Matrix (Subset)')
        return fig

    def plot_cluster_network(self, similarity_matrix, threshold=0.7, figsize=(12, 10)):
        G = nx.Graph()
        for ticker in self.tickers:
            G.add_node(ticker, cluster=self.clusters[ticker])
        for i, t1 in enumerate(self.tickers):
            for j, t2 in enumerate(self.tickers):
                if i < j:
                    sim = similarity_matrix.loc[t1, t2]
                    if sim > threshold:
                        G.add_edge(t1, t2, weight=sim)
        pos = nx.spring_layout(G, k=2, iterations=50, seed=42)
        fig, ax = plt.subplots(figsize=figsize)
        unique_clusters = list(set(self.clusters.values()))
        cmap = plt.get_cmap('tab20')
        colors = cmap(np.linspace(0, 1, len(unique_clusters)))
        color_map = {c: colors[i] for i, c in enumerate(unique_clusters)}

        node_colors = [color_map[self.clusters[node]] for node in G.nodes()]
        nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=300, alpha=0.8, ax=ax)
        edges = G.edges()
        weights = [G[u][v]['weight'] for u, v in edges]
        if weights:
            nx.draw_networkx_edges(G, pos, width=[w * 3 for w in weights], alpha=0.4, ax=ax)
        nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold', ax=ax)
        ax.set_title(f'Stock Network (Correlation > {threshold})')
        ax.axis('off')
        return fig
