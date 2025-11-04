import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import pickle


class StockDataCollector:
    def __init__(self, stock_list, start_date=None, end_date=None):
        self.stock_list = stock_list
        self.end_date = end_date or datetime.now()
        self.start_date = start_date or (self.end_date - timedelta(days=5 * 365))
        self.data = {}

    def download_stocks(self, batch_size=50):

        for i in range(0, len(self.stock_list), batch_size):
            batch = self.stock_list[i:i + batch_size]
            print(f"Downloading batch {i // batch_size + 1}: {batch}")

            try:
                df = yf.download(
                    tickers=' '.join(batch),
                    start=self.start_date,
                    end=self.end_date,
                    interval='1d',
                    group_by='ticker',
                    auto_adjust=True,
                    progress=False
                )

                if isinstance(df.columns, pd.MultiIndex):
                    for ticker in batch:
                        if ticker in df.columns.get_level_values(0):
                            self.data[ticker] = df[ticker]
                else:
                    if len(batch) == 1:
                        self.data[batch[0]] = df

            except Exception as e:
                print(f"Error downloading {batch}: {e}")

    def save_data(self, filepath='stock_data.pkl'):
        with open(filepath, 'wb') as f:
            pickle.dump(self.data, f)
        print(f"Data saved to {filepath}")

    def load_data(self, filepath='stock_data.pkl'):
        with open(filepath, 'rb') as f:
            self.data = pickle.load(f)
        print(f"Data loaded from {filepath}")
