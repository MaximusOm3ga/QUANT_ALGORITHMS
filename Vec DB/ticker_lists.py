from ftplib import FTP
import pandas as pd
from io import StringIO

def fetch_exchange_tickers_ftp(filename):
    ftp = FTP("ftp.nasdaqtrader.com")
    ftp.login()
    ftp.cwd("SymbolDirectory")

    # Check if file exists
    available_files = ftp.nlst()
    if filename not in available_files:
        print(f"⚠️ Skipping missing file: {filename}")
        ftp.quit()
        return []

    data = []
    ftp.retrbinary(f"RETR {filename}", data.append)
    ftp.quit()

    content = b"".join(data).decode("utf-8", errors="ignore")
    df = pd.read_csv(StringIO(content), sep="|")
    df = df.dropna(how="all", axis=1)

    possible_cols = ["Symbol", "ACT Symbol", "NASDAQ Symbol", "SYMBOL"]
    symbol_col = next((col for col in possible_cols if col in df.columns), None)

    if not symbol_col:
        print(f"⚠️ No symbol column found in {filename}, skipping. Columns: {df.columns.tolist()}")
        return []

    df = df[df[symbol_col].notna()]
    return df[symbol_col].tolist()

def main():
    files = {
        "nasdaqlisted.txt": "NASDAQ",
        "otherlisted.txt": "NYSE",
        "amexlisted.txt": "AMEX",
    }

    all_tickers = []
    for file, exch in files.items():
        tickers = fetch_exchange_tickers_ftp(file)
        print(f"Fetched {len(tickers)} from {exch}")
        all_tickers.extend(tickers)

    unique_tickers = sorted(set(all_tickers))
    print(f"✅ Total unique tickers: {len(unique_tickers)}")

    df = pd.DataFrame(unique_tickers, columns=["Ticker"])
    df.to_csv("all_us_stocks.csv", index=False)
    print("💾 Saved to all_us_stocks.csv")

if __name__ == "__main__":
    main()
