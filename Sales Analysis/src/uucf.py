# src/uucf.py
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class UserUserCF:
    def __init__(self, k=40):
        self.k = k
        self.matrix = None
        self.sim_matrix = None
        self.users = None

    def fit(self, train_df):
        # Build user-item rating matrix
        matrix = train_df.pivot(index='CUSTOMERNAME',
                                columns='PRODUCTCODE',
                                values='rating').fillna(0)

        self.matrix = matrix
        self.users = matrix.index

        self.sim_matrix = cosine_similarity(matrix)
        
        return self

    def predict(self, user, item):
        if user not in self.users or item not in self.matrix.columns:
            return 0.1

        user_idx = self.users.get_loc(user)
        
        # Sort neighbors by similarity (descending)
        neighbors = np.argsort(self.sim_matrix[user_idx])[::-1]

        score_sum = 0
        sim_sum = 0

        for n_idx in neighbors[:self.k]:
            if n_idx == user_idx:
                continue

            neighbor_rating = self.matrix.iloc[n_idx].get(item, 0)
            if neighbor_rating == 0:
                continue

            similarity = self.sim_matrix[user_idx, n_idx]
            score_sum += similarity * neighbor_rating
            sim_sum += similarity

        if sim_sum == 0:
            return 0.1

        return score_sum / sim_sum
