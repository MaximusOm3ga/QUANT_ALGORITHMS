QUANT_ALGORITHMS — Vec DB
=========================

Purpose
-------
This folder contains a modular, runnable toolset to:
- Download historical equity price data (via yfinance).
- Compute per-ticker feature vectors (handcrafted features + rolling stats).
- Convert features to compact embeddings (PCA / optional learned methods).
- Build and persist a vector database (FAISS index if installed; otherwise an in-memory fallback) with metadata.
- Provide visualization utilities and a simple demo pipeline.

This README documents every module, how to run the code (demo and full-universe), installation notes (FAISS and other optional packages), common pitfalls, and recommended production practices for using the vector DB in quantitative workflows.

Repository layout (files you will find)
-------------------------------------
- data_col.py
  - StockDataCollector: download OHLCV price data with yfinance and save/load to pickle.

- feature_engineering.py
  - FinancialFeatureEngineer: compute returns, volatility, RSI/macd, OBV, rolling volume features and produce a feature matrix for a list of tickers.

- embeddings.py
  - StockEmbeddingGenerator: multiple embedding generation methods:
    - normalized features (fast default)
    - learned autoencoder (PyTorch)
    - contrastive encoder (PyTorch)
    - pre-trained sentence-transformer usage (for text or feature-to-text experiments)

- similarity.py
  - SimilarityComputer: correlation matrix, DTW distance matrix (dtaidistance), and embedding-based similarity conversions.

- clustering.py
  - StockClusterer: hierarchical clustering (scipy) utilities and dendrogram plotting.

- milvus_db.py
  - MilvusStockDatabase: a simple in-memory vector store used as a lightweight fallback for local testing. Implements insert, search and batch operations. It is not a production DB — it is for local experimentation.

- visualization.py
  - StockVisualization: PCA/t-SNE 2D projections, subset heatmaps, and network visualizations using Matplotlib/Seaborn/NetworkX.

- run_pipeline.py
  - Demo pipeline entrypoint.
  - Default behavior: small set of tickers (AAPL, MSFT, ...), builds features, normalized embeddings, in-memory DB and saves `pipeline_outputs.pkl` and `stocks_pca.png`.
  - New CLI options: `--full` or `--tickers` to delegate to the full pipeline (see below).

- full_pipeline.py
  - Full-universe pipeline designed to build a FAISS-backed vector DB.
  - Default: Scrapes the S&P 500 ticker list from Wikipedia (function `load_sp500_tickers` in `tickers.py`).
  - Steps: batch download (yfinance), compute compact per-ticker feature vectors, standardize + PCA, normalize embeddings, build FAISS IndexFlatIP (cosine similarity via normalized vectors), save index & metadata to `vec_db_data/`.
  - If FAISS is unavailable, falls back to `MilvusStockDatabase` to store embeddings in memory and still writes metadata.

- tickers.py
  - Helpers to load common ticker universes (S&P500 by default) or read tickers from a CSV file.

- visualize_db.py
  - Loads saved pipeline outputs (or runs the pipeline if none exist) and produces three visualization PNGs:
    - stocks_pca_db.png — PCA 2D projection of embeddings
    - stocks_correlation_db.png — heatmap of embedding similarities
    - stocks_network_db.png — network graph of relationships above a threshold

- feat_eng.py
  - Compatibility shim that calls `run_pipeline` for backwards compatibility with older scripts that referenced this filename.

- README.md
  - This file (comprehensive documentation).

- requirements.txt
  - List of dependencies used by this directory (core and optional). See notes below about FAISS and PyTorch on Windows.

- vec_db_data/ (created by `full_pipeline.py`)
  - faiss.index         (if FAISS available)
  - metadata.json       (id -> ticker mapping and simple metadata)
  - transforms.pkl      (pickled scaler + PCA pipeline
  - pipeline_outputs.pkl (summary bundle of tickers and embeddings)

Quick start — recommended (small demo run)
------------------------------------------
1) Create a venv and activate it (Windows cmd.exe):

```cmd
cd "C:\Coding\REPOS\QUANT_ALGORITHMS\Vec DB"
python -m venv .venv
.venv\Scripts\activate
```

2) Install dependencies (fast path):

```cmd
pip install -r requirements.txt
```

If you only want the demo and visualizer to run quickly, installing the heavy optional packages (PyTorch, FAISS) is not strictly necessary. The demo uses normalized features and an in-memory DB.

3) Run the demo pipeline (small set of stocks):

```cmd
python run_pipeline.py
```

Outputs produced by the demo:
- pipeline_outputs.pkl — serialized run outputs (embeddings, tickers, transforms)
- stocks_pca.png — PCA visualization saved in working directory

Full-universe pipeline (S&P500 or custom list)
----------------------------------------------
The project includes a `full_pipeline.py` designed for building a production-style vector DB for a larger ticker universe (S&P500 by default). It performs batch downloads and constructs a FAISS index.

Run with defaults (S&P500 scraped from Wikipedia):

```cmd
python full_pipeline.py
```

Or run via the `run_pipeline` CLI helper:

```cmd
python run_pipeline.py --full
```

To run for a custom list of tickers:

```cmd
python full_pipeline.py --tickers AAPL,MSFT,GOOGL
# or pass a CSV file containing a ticker on each line
python full_pipeline.py --tickers tickers.csv
```

Data and index outputs for the full pipeline are saved under `vec_db_data/`:
- `faiss.index` — FAISS binary index (if FAISS installed)
- `metadata.json` — mapping index id → ticker
- `transforms.pkl` — pickled scaler + PCA transformer used to produce embeddings
- `pipeline_outputs.pkl` — summary bundle (tickers + embeddings) for quick loading

FAISS and platform notes
------------------------
- FAISS provides fast, memory-efficient nearest-neighbor search. The pipeline uses `IndexFlatIP` on L2-normalized vectors which effectively yields cosine similarity ranking.
- Installation on Windows via pip can be problematic due to binary wheel availability. Recommended approaches if `pip install faiss-cpu` fails:
  - Use conda/miniconda: `conda install -c pytorch faiss-cpu` (most reliable on Windows)
  - Use a Linux environment (WSL2 or a Linux server) where `pip install faiss-cpu` is commonly available.
- If FAISS is not installed the pipeline will still run and store embeddings using the in-memory fallback (`MilvusStockDatabase`), but you will lose the performance and persistence benefits of a built FAISS index.

Visualization
-------------
- `visualize_db.py` reads `vec_db_data/pipeline_outputs.pkl` (or triggers the pipeline) and writes three PNGs: PCA, correlation heatmap, network graph. Configure a threshold for network edges via `--threshold`.

API and serving (notes)
-----------------------
- The original monolith included a FastAPI app (removed from the main pipeline during refactor). If you want to expose the vector DB via an API, recommended approaches:
  - Use the FAISS index and metadata to answer nearest-neighbor queries in a small web service (Flask/FastAPI) that loads `faiss.index` and `metadata.json` at startup.
  - For production-grade features (persistence, concurrency, cloud storage), use a managed vector DB (Milvus server, Pinecone, Weaviate). The `milvus_db.py` file provides an in-memory shim that mimics a small subset of Milvus operations for local dev.

Usage example — search via FAISS (pseudo-code)
------------------------------------------------
Load index and metadata (Python):

```python
import faiss
import numpy as np
import json

index = faiss.read_index('vec_db_data/faiss.index')
meta = json.load(open('vec_db_data/metadata.json'))
mapping = {int(k): v for k, v in meta['mapping'].items()}

# query_vector must be produced with the same transforms (scaler+pca) and normalized
D, I = index.search(query_vector.reshape(1, -1), k=10)
neighbors = [(mapping[i], float(D[0, idx])) for idx, i in enumerate(I[0])]
```

Design & engineering notes
--------------------------
- Feature design: the pipeline uses last-N log returns + summary statistics (mean, std, skew, kurt) + a momentum number. This is compact and fast. You can replace this with a learned encoder or add additional fundamental / alternative data.
- Time-awareness: This repository stores a single embedding per ticker representing the most recent lookback window. For time-series applications (e.g., backtesting a signal), compute and persist embeddings for each historical date (rolling window) so you can query using a date-aware universe.
- Reproducibility: Save transformers (scaler + PCA) alongside your index so you can reproduce queries. `transforms.pkl` contains these artifacts.
- Versioning: When updating the embedding pipeline (new features, different PCA dim), write a new index with a versioned filename and keep old indexes for reproducibility.

Limitations and risks (be careful)
----------------------------------
- Survivorship bias: If you use a current-day ticker list to build historical backtests you will bias results; keep historical constituents and delisting info.
- Lookahead bias: Ensure all features and embeddings used for backtests only use data available at the time of signal generation.
- Transaction costs & liquidity: Always include realistic costs in simulations.
- Data quality: yfinance is convenient but not guaranteed for enterprise-grade historical accuracy — consider premium vendors for production work.

Troubleshooting
---------------
- FAISS import error: install via conda or run pipeline without FAISS (fallback will be used). If using conda:

```cmd
conda install -c pytorch faiss-cpu
```

- yfinance returns empty dataframes for some tickers: try lowering `batch_size` or run per-ticker fallback (the pipeline already attempts that). Check `vec_db_data/pipeline_outputs.pkl` to see which tickers were included.

- `visualize_db.py` shows few or no connections in network graph: reduce similarity `--threshold` or increase the number of tickers included.

Development & tests
-------------------
- Add small unit tests for `compute_feature_vector`, `transform_and_reduce`, and index load/save.
- Add integration tests that run the demo pipeline on a small set of tickers and assert presence of output files.

Recommended next steps (practical roadmap)
-----------------------------------------
1. Persist metadata (market cap, exchange, sector) in a small SQLite/Postgres DB and reference it from `metadata.json`.
2. Add incremental upsert capability for FAISS (or maintain versioned indices and a background job to reindex).
3. Add a scheduled refresh job (daily/weekly) to rebuild embeddings and rotate indices.
4. Expose a small FastAPI service that loads `faiss.index` and `metadata.json` and offers a `POST /search` endpoint.
5. Add unit & integration tests, CI, and reproducible environment (conda or pinned wheels).

Contact & contributions
-----------------------
- This code is a development scaffold; contributions welcome. If you want me to add a feature (incremental upsert, API, or streaming refresh), tell me which one and I will implement it.
