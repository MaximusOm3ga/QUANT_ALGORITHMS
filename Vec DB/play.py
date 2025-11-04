import json
import pickle
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import normalize

try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

DATA_DIR = Path("vec_db_data")


def _extract_close_1d(prices: pd.DataFrame) -> Optional[np.ndarray]:
    if prices is None or len(prices) == 0:
        return None
    if isinstance(prices.columns, pd.MultiIndex):
        if ('Close' in prices.columns.get_level_values(0)) or ('Adj Close' in prices.columns.get_level_values(0)):
            if 'Close' in prices.columns.get_level_values(0):
                sub = prices['Close']
            else:
                sub = prices['Adj Close']
            if isinstance(sub, pd.DataFrame):
                if sub.shape[1] == 0:
                    return None
                ser = sub.iloc[:, 0]
            else:
                ser = sub
            return np.asarray(ser.dropna().to_numpy().squeeze(), dtype=np.float32)
    for col in ('Close', 'Adj Close', 'close', 'adj close'):
        if col in prices.columns:
            return np.asarray(prices[col].dropna().to_numpy().squeeze(), dtype=np.float32)
    num = prices.select_dtypes(include=[np.number])
    if num.shape[1] >= 1:
        return np.asarray(num.iloc[:, -1].dropna().to_numpy().squeeze(), dtype=np.float32)
    return None


def compute_feature_vector(prices: pd.DataFrame, lookback: int = 60) -> Optional[np.ndarray]:
    close = _extract_close_1d(prices)
    if close is None or close.shape[0] < lookback + 1:
        return None
    log_close = np.log(close.astype(np.float64))
    logret = np.diff(log_close)
    if logret.shape[0] < lookback:
        return None
    last_rets = logret[-lookback:]
    mean = float(last_rets.mean())
    std = float(last_rets.std(ddof=0))
    skew = float(pd.Series(last_rets).skew())
    kurt = float(pd.Series(last_rets).kurtosis())
    momentum = float(close[-1] / close[-lookback] - 1.0)
    stats = np.array([mean, std, skew, kurt, momentum], dtype=np.float32)
    vec = np.concatenate([last_rets.astype(np.float32), stats], axis=0)
    return vec


def load_metadata() -> dict:
    meta_path = DATA_DIR / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"metadata not found at {meta_path}")
    meta = json.loads(meta_path.read_text())
    mapping = {int(k): v for k, v in meta.get("mapping", {}).items()}
    return mapping


def load_transforms():
    tpath = DATA_DIR / "transforms.pkl"
    if not tpath.exists():
        raise FileNotFoundError(f"transforms not found at {tpath}")
    with open(tpath, "rb") as f:
        return pickle.load(f)


def build_query_embedding(ticker: str, transforms, lookback: int = 60) -> np.ndarray:
    period = f"{max(90, lookback * 2)}d"
    df = yf.download(
        ticker,
        period=period,
        interval="1d",
        progress=False,
        auto_adjust=True,
        group_by="column"
    )
    if df is None or df.empty:
        raise RuntimeError(f"Failed to download prices for {ticker}")
    vec = compute_feature_vector(df, lookback=lookback)
    if vec is None:
        raise RuntimeError(f"Not enough history to compute features for {ticker} with lookback={lookback}")
    scaler = transforms.get("scaler")
    pca = transforms.get("pca")
    Xs = scaler.transform(vec.reshape(1, -1)) if scaler is not None else vec.reshape(1, -1)
    Xp = pca.transform(Xs) if pca else Xs
    Xp = normalize(Xp, axis=1, norm="l2").astype(np.float32)
    return Xp.reshape(-1)


def query_similar(ticker: str, k: int = 10, lookback: int = 60) -> List[Tuple[str, float]]:
    mapping = load_metadata()
    transforms = load_transforms()
    q = build_query_embedding(ticker, transforms, lookback=lookback).astype(np.float32)
    if HAS_FAISS and (DATA_DIR / "faiss.index").exists():
        idx = faiss.read_index(str(DATA_DIR / "faiss.index"))
        q2 = q.reshape(1, -1).astype(np.float32)
        D, I = idx.search(q2, k)
        results = []
        for score, iid in zip(D[0], I[0]):
            if int(iid) == -1:
                continue
            results.append((mapping.get(int(iid), "UNKNOWN"), float(score)))
        return results
    bundle_p = DATA_DIR / "pipeline_outputs.pkl"
    if not bundle_p.exists():
        raise FileNotFoundError(f"No FAISS index and no pipeline outputs fallback at {bundle_p}")
    with open(bundle_p, "rb") as f:
        bundle = pickle.load(f)
    embeddings = np.asarray(bundle["embeddings"], dtype=np.float32)
    tickers = bundle["tickers"]
    embeddings = normalize(embeddings, axis=1, norm="l2").astype(np.float32)
    scores = embeddings @ q.reshape(-1)
    idxs = np.argsort(-scores)[:k]
    return [(tickers[i], float(scores[i])) for i in idxs]


if __name__ == "__main__":
    ticker=input("Stock:")
    k=int(input("K value:"))
    res = query_similar(ticker, k=k, lookback=60)
    for t, s in res:
        print(f"{t}\t{ s :.6f}")
