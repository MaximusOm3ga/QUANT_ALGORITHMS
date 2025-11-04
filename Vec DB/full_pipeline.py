# python
from pathlib import Path
import argparse
import json
import re
import time
import random
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler, normalize

try:
    import faiss
    HAS_FAISS = True
except Exception:
    HAS_FAISS = False

from tickers import load_sp500_tickers, load_tickers_from_file

DATA_DIR = Path("vec_db_data")
DATA_DIR.mkdir(exist_ok=True)


class RateLimitHit(Exception):
    pass


def _is_rate_limited(msg: str) -> bool:
    m = msg or ""
    return ("Rate limited" in m) or ("Too Many Requests" in m) or ("YFRateLimitError" in m) or ("429" in m)


def yf_download_with_retry(
    symbols,
    period,
    interval,
    group_by,
    threads,
    progress,
    auto_adjust,
    max_retries: int = 8,
    base_sleep: float = 2.0,
    jitter: float = 0.35,
):
    last_rate = False
    for attempt in range(max_retries):
        try:
            return yf.download(
                symbols,
                period=period,
                interval=interval,
                group_by=group_by,
                threads=threads,
                progress=progress,
                auto_adjust=auto_adjust,
            )
        except Exception as e:
            msg = f"{type(e).__name__}: {e}"
            if _is_rate_limited(msg):
                last_rate = True
                sleep_s = base_sleep * (2 ** attempt)
                sleep_s *= 1.0 + random.uniform(-jitter, jitter)
                time.sleep(sleep_s)
                continue
            raise
    if last_rate:
        raise RateLimitHit("Rate limited after retries")
    return None


def batch_download(
    tickers: List[str],
    period: str = "3y",
    interval: str = "1d",
    batch_size: int = 40,
    batch_pause: float = 1.0,
    max_retries: int = 8,
    global_cooldown: float = 90.0,
    min_batch_size: int = 8,
    adaptive: bool = True,
) -> dict:
    all_prices = {}
    n = len(tickers)
    i = 0
    curr_bs = max(1, batch_size)
    while i < n:
        curr_bs = min(curr_bs, n - i)
        batch = tickers[i:i + curr_bs]
        try:
            df = yf_download_with_retry(
                batch,
                period=period,
                interval=interval,
                group_by="ticker",
                threads=False,
                progress=False,
                auto_adjust=True,
                max_retries=max_retries,
                base_sleep=3.0,
            )
        except RateLimitHit:
            if adaptive and curr_bs > min_batch_size:
                curr_bs = max(min_batch_size, curr_bs // 2)
            time.sleep(global_cooldown)
            continue

        if df is None or (hasattr(df, "empty") and df.empty):
            for t in batch:
                got = False
                for _ in range(2):
                    try:
                        dft = yf_download_with_retry(
                            t,
                            period=period,
                            interval=interval,
                            group_by="column",
                            threads=False,
                            progress=False,
                            auto_adjust=True,
                            max_retries=max_retries,
                            base_sleep=2.0,
                        )
                        if dft is not None and hasattr(dft, "empty") and not dft.empty:
                            all_prices[t] = dft
                            got = True
                            break
                    except RateLimitHit:
                        time.sleep(global_cooldown)
                        continue
                if not got:
                    pass
            time.sleep(batch_pause)
            i += curr_bs
            continue

        if hasattr(df, "columns") and isinstance(df.columns, pd.MultiIndex):
            for t in batch:
                try:
                    if t in df.columns.get_level_values(0):
                        sub = df[t]
                        sub = sub.dropna(how="all") if hasattr(sub, "dropna") else sub
                        if not getattr(sub, "empty", False):
                            all_prices[t] = sub
                except Exception:
                    continue
        else:
            if len(batch) == 1 and not getattr(df, "empty", False):
                all_prices[batch[0]] = df

        time.sleep(batch_pause)
        i += curr_bs
    return all_prices


def _sanitize_symbol(sym: str) -> Optional[str]:
    if not sym:
        return None
    s = sym.strip().upper()
    if "FILE CREATION TIME" in s or " " in s:
        return None
    s = s.replace("/", "-")
    s = re.sub(r"\$([A-Z0-9]+)$", r"-P\1", s)
    s = re.sub(r"\.([A-Z0-9]+)$", r"-\1", s)
    drop_suffixes = (".W", ".WS", ".U", "-W", "-WS", "-U")
    if any(s.endswith(suf) for suf in drop_suffixes):
        return None
    s = re.sub(r"[^A-Z0-9\-]", "", s)
    if len(s) == 0:
        return None
    return s


def sanitize_tickers(tickers: List[str]) -> List[str]:
    out, seen = [], set()
    for t in tickers:
        st = _sanitize_symbol(t)
        if not st or st in seen:
            continue
        seen.add(st)
        out.append(st)
    return out


def _extract_close_1d(prices: pd.DataFrame) -> Optional[np.ndarray]:
    if prices is None or len(prices) == 0:
        return None
    if isinstance(prices.columns, pd.MultiIndex):
        sub = None
        if "Close" in prices.columns.get_level_values(0):
            sub = prices["Close"]
        elif "Adj Close" in prices.columns.get_level_values(0):
            sub = prices["Adj Close"]
        if sub is None:
            return None
        if isinstance(sub, pd.DataFrame):
            if sub.shape[1] == 0:
                return None
            ser = sub.iloc[:, 0]
        else:
            ser = sub
        return ser.dropna().to_numpy().astype(np.float64).squeeze()
    for col in ("Close", "Adj Close"):
        if col in prices.columns:
            return prices[col].dropna().to_numpy().astype(np.float64).squeeze()
    num = prices.select_dtypes(include=[np.number])
    if num.shape[1] >= 1:
        return num.iloc[:, -1].dropna().to_numpy().astype(np.float64).squeeze()
    return None


def compute_feature_vector(prices: pd.DataFrame, lookback: int = 60) -> Optional[np.ndarray]:
    close = _extract_close_1d(prices)
    if close is None or close.shape[0] < lookback + 1:
        return None
    logret = np.diff(np.log(close))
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


def build_feature_matrix(price_dict: dict, lookback: int = 60) -> Tuple[List[str], np.ndarray]:
    tickers, feats = [], []
    for t, df in price_dict.items():
        try:
            v = compute_feature_vector(df, lookback=lookback)
            if v is None:
                continue
            tickers.append(t)
            feats.append(v)
        except Exception:
            continue
    if not feats:
        raise RuntimeError("No valid feature vectors computed")
    X = np.vstack(feats)
    return tickers, X


def transform_and_reduce(X: np.ndarray, n_components: int = 64):
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    n_samples, n_features = Xs.shape
    max_comp = min(n_samples, n_features)
    if n_samples < 2 or max_comp < 1:
        Xp = normalize(Xs, axis=1, norm="l2").astype(np.float32)
        return Xp, {"scaler": scaler, "pca": None}
    n_components = min(n_components, max_comp)
    pca = PCA(n_components=n_components)
    Xp = pca.fit_transform(Xs)
    Xp = normalize(Xp, axis=1, norm="l2").astype(np.float32)
    return Xp, {"scaler": scaler, "pca": pca}


def build_faiss_index(embeddings: np.ndarray):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    return index


def save_index_and_meta(index, tickers: List[str], transforms: dict, out_dir: Path = DATA_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "faiss.index"
    meta_path = out_dir / "metadata.json"
    transforms_path = out_dir / "transforms.pkl"
    if HAS_FAISS and index is not None:
        faiss.write_index(index, str(index_path))
    meta = {"mapping": {str(i): t for i, t in enumerate(tickers)}, "num": len(tickers)}
    meta_path.write_text(json.dumps(meta, indent=2))
    import pickle
    with open(transforms_path, "wb") as f:
        pickle.dump(transforms, f, protocol=pickle.HIGHEST_PROTOCOL)


def save_outputs_bundle(price_dict: dict, tickers: List[str], embeddings: np.ndarray, transforms: dict, out_dir: Path = DATA_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "pipeline_outputs.pkl", "wb") as f:
        import pickle
        pickle.dump({"tickers": tickers, "embeddings": embeddings, "transforms": transforms}, f, protocol=pickle.HIGHEST_PROTOCOL)


def resolve_tickers_arg(arg_val: Optional[str]) -> Optional[List[str]]:
    if not arg_val:
        return None
    p = Path(arg_val)
    if p.exists():
        return load_tickers_from_file(str(p))
    if arg_val.lower() in {"all_us", "all_us_stocks"}:
        cache = DATA_DIR / "all_us_tickers.txt"
        if cache.exists():
            return load_tickers_from_file(str(cache))
        raise FileNotFoundError("Alias 'all_us_stocks' requires cached list at 'vec_db_data/all_us_tickers.txt'.")
    return arg_val.split(",")


def main(
    tickers: Optional[List[str]] = None,
    period: str = "3y",
    interval: str = "1d",
    lookback: int = 60,
    n_components: int = 64,
    batch_size: int = 40,
    batch_pause: float = 1.0,
    max_retries: int = 8,
):
    if tickers is None:
        tickers = load_sp500_tickers()
    if isinstance(tickers, str):
        tickers = resolve_tickers_arg(tickers) or []
    tickers = sanitize_tickers(tickers or [])
    if not tickers:
        raise RuntimeError("No tickers to process after sanitization.")
    print(f"Building DB for {len(tickers)} tickers (period={period}, interval={interval})", flush=True)

    price_dict = batch_download(
        tickers,
        period=period,
        interval=interval,
        batch_size=batch_size,
        batch_pause=batch_pause,
        max_retries=max_retries,
    )
    print(f"Downloaded {len(price_dict)} ticker price series", flush=True)

    failed = sorted(set(tickers) - set(price_dict.keys()))
    if failed:
        (DATA_DIR / "failed_tickers.txt").write_text("\n".join(failed))

    tickers_used, X = build_feature_matrix(price_dict, lookback=lookback)
    print(f"Computed feature matrix: {X.shape} for {len(tickers_used)} tickers", flush=True)

    Xp, transforms = transform_and_reduce(X, n_components=n_components)
    print(f"Embeddings reduced to {Xp.shape}", flush=True)

    if HAS_FAISS:
        index = build_faiss_index(Xp)
        save_index_and_meta(index, tickers_used, transforms)
        print(f"Saved FAISS index and metadata to {DATA_DIR}", flush=True)
    else:
        save_index_and_meta(None, tickers_used, transforms)
        print("FAISS not available; saved metadata only", flush=True)

    save_outputs_bundle(price_dict, tickers_used, Xp, transforms)
    print("Saved pipeline outputs bundle", flush=True)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build vector DB for a ticker universe")
    parser.add_argument("--tickers", help="CSV/TXT path, comma list, or alias `all_us_stocks`", default=None)
    parser.add_argument("--period", default="3y")
    parser.add_argument("--interval", default="1d")
    parser.add_argument("--lookback", type=int, default=60)
    parser.add_argument("--n_components", type=int, default=64)
    parser.add_argument("--batch_size", type=int, default=40)
    parser.add_argument("--batch_pause", type=float, default=1.0)
    parser.add_argument("--max_retries", type=int, default=8)
    args = parser.parse_args()

    tickers_arg = None
    if args.tickers:
        tickers_arg = resolve_tickers_arg(args.tickers)

    main(
        tickers=tickers_arg,
        period=args.period,
        interval=args.interval,
        lookback=args.lookback,
        n_components=args.n_components,
        batch_size=args.batch_size,
        batch_pause=args.batch_pause,
        max_retries=args.max_retries,
    )
