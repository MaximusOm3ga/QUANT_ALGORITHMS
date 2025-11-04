from data_col import StockDataCollector
from feature_engineering import FinancialFeatureEngineer
from embeddings import StockEmbeddingGenerator
from similarity import SimilarityComputer
from clustering import StockClusterer
from milvus_db import MilvusStockDatabase
from visualization import StockVisualization
import pickle
import argparse


def run_demo_pipeline(stock_list=None, save_outputs=True):
    stock_list = stock_list or [
        'AAPL', 'MSFT', 'GOOGL', 'AMZN', 'NVDA',
        'META', 'TSLA', 'XOM', 'JPM', 'V'
    ]

    collector = StockDataCollector(stock_list)
    collector.download_stocks()
    if save_outputs:
        collector.save_data('stock_prices.pkl')

    price_data = collector.data
    engineer = FinancialFeatureEngineer(price_data)
    feature_matrix, tickers, feature_names = engineer.build_feature_matrix()
    print('Feature matrix shape:', feature_matrix.shape)

    emb_gen = StockEmbeddingGenerator(feature_matrix, tickers)
    embeddings = emb_gen.method_2_normalized_features()

    sim_comp = SimilarityComputer(price_data, embeddings)
    corr_matrix = sim_comp.compute_correlation_matrix()
    print('Correlation matrix shape:', corr_matrix.shape)

    emb_sim = sim_comp.compute_embedding_similarity()
    print('Embedding similarity shape:', emb_sim.shape)

    clusterer = StockClusterer(emb_sim)
    clusters = clusterer.perform_clustering(method='average', n_clusters=min(10, len(tickers)))
    print('Clusters computed')

    milvus_db = MilvusStockDatabase()
    milvus_db.create_collection(collection_name='stocks_prod', embedding_dim=len(list(embeddings.values())[0]))

    stocks_data = []
    for t in tickers:
        stocks_data.append({
            'ticker': t,
            'company_name': t,
            'sector': f"cluster_{clusters[t]}",
            'embedding': embeddings[t]
        })

    milvus_db.insert_stocks('stocks_prod', stocks_data)
    print('Inserted stocks into in-memory DB')

    sample = milvus_db.search_similar_stocks('stocks_prod', embeddings[tickers[0]], limit=5)
    print('Sample search results for', tickers[0], sample[:3])

    viz = StockVisualization(embeddings, tickers, clusters)
    fig = viz.plot_2d_embedding(method='pca')
    fig_path = 'stocks_pca.png'
    fig.savefig(fig_path, dpi=150, bbox_inches='tight')
    print('Saved PCA plot to', fig_path)

    outputs = {
        'collector': collector,
        'feature_matrix': feature_matrix,
        'tickers': tickers,
        'embeddings': embeddings,
        'corr_matrix': corr_matrix,
        'emb_sim': emb_sim,
        'clusters': clusters,
        'milvus_db': milvus_db
    }

    if save_outputs:
        with open('pipeline_outputs.pkl', 'wb') as f:
            pickle.dump(outputs, f, protocol=pickle.HIGHEST_PROTOCOL)
        print('Saved pipeline outputs to pipeline_outputs.pkl')

    return outputs


def main():
    parser = argparse.ArgumentParser(description='Run demo pipeline or full pipeline')
    parser.add_argument('--full', action='store_true', help='Run the full pipeline that builds a FAISS DB for a large universe')
    parser.add_argument('--tickers', help='Comma-separated tickers to run full pipeline on (delegates to full_pipeline)')
    args = parser.parse_args()

    if args.full or args.tickers:
        try:
            from full_pipeline import main as full_main
        except Exception as e:
            print('full_pipeline module not available or failed to import:', e)
            return
        tickers_arg = None
        if args.tickers:
            tickers_arg = args.tickers.split(',')
        full_main(tickers=tickers_arg)
    else:
        run_demo_pipeline()


if __name__ == '__main__':
    main()
