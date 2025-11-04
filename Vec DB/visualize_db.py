from pathlib import Path
import argparse
import pickle
import numpy as np
from typing import Dict, List

from run_pipeline import main as run_pipeline_main
from visualization import StockVisualization


DEFAULT_DB_PKL = Path("vec_db_data/pipeline_outputs.pkl")


def load_pipeline_outputs(pkl_path: Path | None = None):
    p = Path(pkl_path) if pkl_path else DEFAULT_DB_PKL
    if p.exists():
        with p.open("rb") as f:
            outputs = pickle.load(f)
        return outputs
    outputs = run_pipeline_main(save_outputs=True)
    return outputs


def to_embeddings_dict(embeddings, tickers: List[str]) -> Dict[str, np.ndarray]:
    if isinstance(embeddings, dict):
        return embeddings
    emb_arr = np.asarray(embeddings)
    return {t: emb_arr[i] for i, t in enumerate(tickers)}


def compute_embedding_similarity(embeddings_any, tickers: List[str]):
    emb_dict = to_embeddings_dict(embeddings_any, tickers)
    tickers = list(tickers)
    emb_matrix = np.array([emb_dict[t] for t in tickers])
    norms = np.linalg.norm(emb_matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    sim = (emb_matrix @ emb_matrix.T) / (norms @ norms.T)
    import pandas as pd
    sim_df = pd.DataFrame(sim, index=tickers, columns=tickers)
    return sim_df, emb_dict


def main(pipeline_pkl: str | None = None, threshold: float = 0.6):
    outputs = load_pipeline_outputs(Path(pipeline_pkl) if pipeline_pkl else None)

    embeddings_any = outputs["embeddings"]
    tickers = outputs["tickers"]
    clusters = outputs.get("clusters") or {t: 0 for t in tickers}

    sim_df, emb_dict = compute_embedding_similarity(embeddings_any, tickers)

    viz = StockVisualization(emb_dict, tickers, clusters)

    fig1 = viz.plot_2d_embedding(method="pca")
    fig1.savefig("stocks_pca_db.png", dpi=150, bbox_inches="tight")

    fig2 = viz.plot_correlation_heatmap(sim_df)
    fig2.savefig("stocks_correlation_db.png", dpi=150, bbox_inches="tight")

    fig3 = viz.plot_cluster_network(sim_df, threshold=threshold)
    fig3.savefig("stocks_network_db.png", dpi=150, bbox_inches="tight")

    print("Saved: stocks_pca_db.png, stocks_correlation_db.png, stocks_network_db.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize vector DB outputs")
    parser.add_argument("--pkl", help="Path to pipeline_outputs.pkl (defaults to vec_db_data/pipeline_outputs.pkl)", default=None)
    parser.add_argument("--threshold", help="Similarity threshold for network edges", type=float, default=0.6)
    args = parser.parse_args()
    main(pipeline_pkl=args.pkl, threshold=args.threshold)
