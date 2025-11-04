import pandas as pd
from typing import List
from pathlib import Path
import requests
import time

CACHE_DIR = Path("vec_db_data")
CACHE_DIR.mkdir(exist_ok=True)
SP500_CACHE = CACHE_DIR / "sp500_tickers.txt"


def load_sp500_tickers(max_retries: int = 3, backoff: float = 1.0) -> List[str]:
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36"
    }

    last_exc = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, headers=headers, timeout=10)
            if resp.status_code == 200 and resp.text:
                tables = pd.read_html(resp.text)
                if not tables:
                    raise RuntimeError("No tables found on Wikipedia page")
                df = tables[0]
                if 'Symbol' in df.columns:
                    symbols = df['Symbol'].astype(str).tolist()
                elif 'Ticker' in df.columns:
                    symbols = df['Ticker'].astype(str).tolist()
                else:
                    symbols = df.iloc[:, 0].astype(str).tolist()
                symbols = [s.replace('.', '-') for s in symbols]
                try:
                    SP500_CACHE.write_text('\n'.join(symbols))
                except Exception:
                    pass
                return symbols
            else:
                last_exc = RuntimeError(f"HTTP {resp.status_code} when fetching {url}")
        except Exception as e:
            last_exc = e
        time.sleep(backoff * attempt)

    if SP500_CACHE.exists():
        try:
            lines = [l.strip() for l in SP500_CACHE.read_text().splitlines() if l.strip()]
            if lines:
                return lines
        except Exception:
            pass

    raise RuntimeError(
        "Failed to fetch S&P500 tickers from Wikipedia (HTTP 403 or network error). "
        "Provide a local ticker list via --tickers (comma-separated or path to CSV), "
        "or create a cache file at vec_db_data/sp500_tickers.txt with one ticker per line. "
        f"Last error: {last_exc}"
    )


def load_tickers_from_file(path: str) -> List[str]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(path)
    df = pd.read_csv(p, header=None)
    return df[0].astype(str).tolist()
