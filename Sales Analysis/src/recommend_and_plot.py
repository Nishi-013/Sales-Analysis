# src/recommend_and_plot.py  
from preprocess import *
from cbf import ContentBasedRecommender
from uucf import UserUserCF
from svd import SVDRecommender
from sklearn.metrics.pairwise import cosine_similarity  
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os

def get_top_recommendations(model, user, train_df, item_features, top_k=5, model_name="", uucf_model=None, svd_model=None):
    """
    Get top K recommendations and scores for any model.
    """
    history = get_user_history(train_df, user)
    all_items = train_df['PRODUCTCODE'].unique()
    
    if model_name == "CBF":
        recs = model.recommend(history, top_k=top_k)
        item_matrix = item_features.drop('PRODUCTCODE', axis=1).values
        profile = np.mean([item_matrix[item_features[item_features['PRODUCTCODE'] == item].index[0]] for item in history if item in item_features['PRODUCTCODE'].values], axis=0)
        scores_array = cosine_similarity([profile], item_matrix)[0]
        scores_dict = {item_features.iloc[i]['PRODUCTCODE']: scores_array[i] for i in range(len(item_features))}
        # Filter out history and get top scores
        filtered_scores = {item: score for item, score in scores_dict.items() if item not in history}
        top_items = sorted(filtered_scores, key=filtered_scores.get, reverse=True)[:top_k]
        scores = [filtered_scores[item] for item in top_items]
        return top_items, scores
    else:
        pred_scores = {}
        for item in all_items:
            if item not in history:
                if model_name == "UUCF":
                    pred = model.predict(user, item)
                elif model_name == "SVD":
                    pred = model.predict(user, item)
                elif model_name == "Hybrid":
                    pred = 0.7 * uucf_model.predict(user, item) + 0.3 * svd_model.predict(user, item)
                pred_scores[item] = max(0.1, pred)  
        top_items = sorted(pred_scores, key=pred_scores.get, reverse=True)[:top_k]
        scores = [pred_scores[item] for item in top_items]
        return top_items, scores

def plot_recommendations(model_name, recs, scores, user):
    """Bar graph for one algorithm's top 5."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ranks = range(1, len(recs) + 1)
    bars = ax.bar(ranks, scores, color='skyblue', alpha=0.7)
    ax.set_xlabel('Rank')
    ax.set_ylabel('Recommendation Score')
    ax.set_title(f'Top 5 Recommendations for {user} - {model_name}')
    ax.set_xticks(ranks)
    ax.set_xticklabels([f'{r[:8]}...' for r in recs], rotation=45, ha='right')
    
    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(scores)*0.01,
                f'{score:.2f}', ha='center', va='bottom')
    
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig(f"results/{model_name}_top5_plot.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved: results/{model_name}_top5_plot.png")

def main():
    df = load_data()
    interactions = create_interactions(df)
    item_features = create_item_features(df)
    train, test = split_train_test(interactions)
    
    cbf_model = ContentBasedRecommender(item_features)
    uucf_model = UserUserCF(k=15).fit(train)
    svd_model = SVDRecommender(n_factors=40).fit(train)
    
    sample_user = 'Euro Shopping Channel'
    print(f"Generating top 5 recommendations for user: {sample_user}\n")
    
    # CBF
    recs_cbf, scores_cbf = get_top_recommendations(cbf_model, sample_user, train, item_features, model_name="CBF")
    print(f"--- CBF ---")
    print(f"Top 5 Products: {recs_cbf}")
    print(f"Scores: {scores_cbf}")
    plot_recommendations("CBF", recs_cbf, scores_cbf, sample_user)
    
    # UUCF
    recs_uucf, scores_uucf = get_top_recommendations(uucf_model, sample_user, train, item_features, model_name="UUCF")
    print(f"\n--- UUCF ---")
    print(f"Top 5 Products: {recs_uucf}")
    print(f"Scores: {scores_uucf}")
    plot_recommendations("UUCF", recs_uucf, scores_uucf, sample_user)
    
    # SVD
    recs_svd, scores_svd = get_top_recommendations(svd_model, sample_user, train, item_features, model_name="SVD")
    print(f"\n--- SVD ---")
    print(f"Top 5 Products: {recs_svd}")
    print(f"Scores: {scores_svd}")
    plot_recommendations("SVD", recs_svd, scores_svd, sample_user)
    
    # Hybrid
    recs_hybrid, scores_hybrid = get_top_recommendations(None, sample_user, train, item_features, model_name="Hybrid", uucf_model=uucf_model, svd_model=svd_model)
    print(f"\n--- Hybrid ---")
    print(f"Top 5 Products: {recs_hybrid}")
    print(f"Scores: {scores_hybrid}")
    plot_recommendations("Hybrid", recs_hybrid, scores_hybrid, sample_user)
    
    # Summary CSV
    summary = pd.DataFrame({
        'Algorithm': ['CBF', 'UUCF', 'SVD', 'Hybrid'],
        'Top5_Products': [', '.join(recs_cbf), ', '.join(recs_uucf), ', '.join(recs_svd), ', '.join(recs_hybrid)],
        'Avg_Score': [np.mean(scores_cbf), np.mean(scores_uucf), np.mean(scores_svd), np.mean(scores_hybrid)]
    })
    summary.to_csv("results/top5_summary.csv", index=False)
    print(f"\nSummary saved: results/top5_summary.csv")
    print(summary)

if __name__ == "__main__":
    main()