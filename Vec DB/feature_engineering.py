import numpy as np


class FinancialFeatureEngineer:
    def __init__(self, price_data_dict):
        self.price_data = price_data_dict

    def compute_returns(self, ticker, periods=(1, 5, 20, 60, 252)):
        prices = self.price_data[ticker]["Close"]
        returns = {}
        for p in periods:
            log_returns = np.log(prices / prices.shift(p))
            returns[f"return_{p}d"] = log_returns.iloc[-1]
        return returns

    def compute_volatility(self, ticker, window=20):
        prices = self.price_data[ticker]["Close"]
        returns = np.log(prices / prices.shift(1)).dropna()
        volatility = returns.rolling(window).std().iloc[-1]
        return {"volatility": volatility}

    def compute_momentum_indicators(self, ticker):
        prices = self.price_data[ticker]["Close"]
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        ema12 = prices.ewm(span=12, adjust=False).mean()
        ema26 = prices.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        signal = macd.ewm(span=9, adjust=False).mean()
        return {"rsi": rsi.iloc[-1], "macd": macd.iloc[-1], "macd_signal": signal.iloc[-1]}

    def compute_volume_features(self, ticker):
        df = self.price_data[ticker]
        obv = (np.sign(df["Close"].diff()) * df["Volume"]).fillna(0).cumsum()
        vol_ma = df["Volume"].rolling(20).mean()
        vol_ratio = df["Volume"].iloc[-1] / vol_ma.iloc[-1]
        return {"obv": obv.iloc[-1], "volume_ratio": vol_ratio}

    def extract_all_features(self, ticker):
        features = {}
        features.update(self.compute_returns(ticker))
        features.update(self.compute_volatility(ticker))
        features.update(self.compute_momentum_indicators(ticker))
        features.update(self.compute_volume_features(ticker))
        return features

    def build_feature_matrix(self):
        feature_dict = {}
        feature_names = []
        for ticker in self.price_data.keys():
            try:
                features = self.extract_all_features(ticker)
                feature_dict[ticker] = features
                if not feature_names:
                    feature_names = list(features.keys())
            except Exception:
                continue
        tickers = list(feature_dict.keys())
        feature_matrix = np.array([[feature_dict[t][f] for f in feature_names] for t in tickers])
        return feature_matrix, tickers, feature_names
