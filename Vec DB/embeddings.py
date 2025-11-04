from sklearn.preprocessing import StandardScaler


class StockEmbeddingGenerator:
    def __init__(self, feature_matrix, tickers):
        self.feature_matrix = feature_matrix
        self.tickers = tickers
        self.embeddings = {}

    def method_1_learned_embedding(self, embedding_dim=128, epochs=100, device=None):
        import torch
        import torch.nn as nn
        from torch.optim import Adam

        scaler = StandardScaler()
        normalized = scaler.fit_transform(self.feature_matrix)

        class Autoencoder(nn.Module):
            def __init__(self, input_dim, embed_dim):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Linear(input_dim, 256),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(256, 128),
                    nn.ReLU(),
                    nn.Linear(128, embed_dim),
                )
                self.decoder = nn.Sequential(
                    nn.Linear(embed_dim, 128),
                    nn.ReLU(),
                    nn.Linear(128, 256),
                    nn.ReLU(),
                    nn.Linear(256, input_dim),
                )

            def forward(self, x):
                encoded = self.encoder(x)
                decoded = self.decoder(encoded)
                return encoded, decoded

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device)

        model = Autoencoder(self.feature_matrix.shape[1], embedding_dim).to(device)
        optimizer = Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        X_tensor = torch.FloatTensor(normalized).to(device)

        for epoch in range(epochs):
            model.train()
            encoded = model.encoder(X_tensor)
            decoded = model.decoder(encoded)
            loss = criterion(decoded, X_tensor)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            embeddings = model.encoder(X_tensor).cpu().numpy()

        return {ticker: embeddings[i] for i, ticker in enumerate(self.tickers)}

    def method_2_normalized_features(self):
        scaler = StandardScaler()
        normalized = scaler.fit_transform(self.feature_matrix)
        return {ticker: normalized[i] for i, ticker in enumerate(self.tickers)}

    def method_3_contrastive_learning(self, embedding_dim=128, epochs=100, device=None):
        import torch
        import torch.nn as nn
        from torch.optim import Adam

        scaler = StandardScaler()
        normalized = scaler.fit_transform(self.feature_matrix)
        X_tensor = torch.FloatTensor(normalized)

        encoder = nn.Sequential(
            nn.Linear(X_tensor.shape[1], 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, embedding_dim),
        )

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device)

        encoder = encoder.to(device)
        X_tensor = X_tensor.to(device)

        optimizer = Adam(encoder.parameters(), lr=1e-3)

        for epoch in range(epochs):
            optimizer.zero_grad()
            embeddings = encoder(X_tensor)
            similarity = torch.mm(embeddings, embeddings.t())
            positive_mask = torch.eye(len(self.tickers), device=device, dtype=torch.bool)
            loss = -torch.sum(similarity[positive_mask]) + torch.sum(torch.exp(similarity))
            loss.backward()
            optimizer.step()

        encoder.eval()
        with torch.no_grad():
            embeddings = encoder(X_tensor).cpu().numpy()

        return {ticker: embeddings[i] for i, ticker in enumerate(self.tickers)}

    def method_4_pretrained_transformer(self, model_name='all-MiniLM-L6-v2'):
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        texts = []
        for idx, ticker in enumerate(self.tickers):
            values = self.feature_matrix[idx][:6]
            features_text = " ".join([f"v{j}_{val:.3f}" for j, val in enumerate(values)])
            texts.append(features_text)

        embeddings = model.encode(texts, convert_to_numpy=True)
        return {ticker: embeddings[i] for i, ticker in enumerate(self.tickers)}
