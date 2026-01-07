from sklearn.decomposition import TruncatedSVD
import pandas as pd
import numpy as np

class SVDRecommender:
    def __init__(self, n_factors=40):
        self.n_factors = n_factors
        self.svd = TruncatedSVD(n_components=n_factors, random_state=42)
        self.global_mean = 0
        self.user_bias = None
        self.item_bias = None
        self.matrix = None

    def fit(self, train_df):
        # Create dense user-item matrix
        self.matrix = train_df.pivot(index='CUSTOMERNAME', columns='PRODUCTCODE', values='rating').fillna(0)
        
        # Compute biases
        self.global_mean = self.matrix.values.mean()
        self.user_bias = self.matrix.mean(axis=1)
        self.item_bias = self.matrix.mean(axis=0)
        
        # Normalize: r_ui - μ - b_u - b_i
        normalized = self.matrix.copy()
        for u in self.matrix.index:
            for i in self.matrix.columns:
                if self.matrix.loc[u, i] > 0:
                    normalized.loc[u, i] -= self.global_mean + self.user_bias[u] + self.item_bias[i]
        
        # Apply SVD
        U = self.svd.fit_transform(normalized.fillna(0))
        Vt = self.svd.components_
        predicted = np.dot(U, Vt)
        
        # Reconstruct final matrix
        self.predicted = pd.DataFrame(
            predicted + self.global_mean + 
            self.user_bias.values.reshape(-1, 1) + 
            self.item_bias.values.reshape(1, -1),
            index=self.matrix.index,
            columns=self.matrix.columns
        )
        return self

    def predict(self, user, item):
        if user not in self.predicted.index or item not in self.predicted.columns:
            return self.global_mean + self.user_bias.get(user, 0) + self.item_bias.get(item, 0)
        return self.predicted.loc[user, item]