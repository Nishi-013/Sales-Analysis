# src/cbf.py
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

class ContentBasedRecommender:
    def __init__(self, item_features_df):
        self.item_features = item_features_df.set_index('PRODUCTCODE')
        self.scaler = StandardScaler()
        self.item_matrix = self.scaler.fit_transform(self.item_features)
        self.sim_matrix = cosine_similarity(self.item_matrix)
        self.item_ids = self.item_features.index.tolist()
        self.item_id_to_idx = {item: idx for idx, item in enumerate(self.item_ids)}

    def recommend(self, user_history, top_k=5):
        if not user_history:
            return []

        user_profile = np.zeros(self.item_matrix.shape[1])
        count = 0

        for item in user_history:
            if item in self.item_id_to_idx:
                idx = self.item_id_to_idx[item]
                user_profile += self.item_matrix[idx]
                count += 1

        if count > 0:
            user_profile /= count

        scores = cosine_similarity([user_profile], self.item_matrix)[0]
        scores = pd.Series(scores, index=self.item_ids)

        scores = scores.drop([i for i in user_history if i in scores.index], errors="ignore")

        return scores.nlargest(top_k).index.tolist()

    # allows scoring individual items
    def score_item(self, item):
        if item not in self.item_id_to_idx:
            return 0

        idx = self.item_id_to_idx[item]
        similarities = self.sim_matrix[idx]

        return np.mean(similarities)

    # score item relative to only items in product line
    def score_item_in_group(self, item, group_items):
        if item not in self.item_id_to_idx:
            return 0

        idx = self.item_id_to_idx[item]

        group_indices = [
            self.item_id_to_idx[g] for g in group_items 
            if g in self.item_id_to_idx and g != item
        ]

        if not group_indices:
            return 0

        sims = self.sim_matrix[idx, group_indices]
        return sims.mean()

