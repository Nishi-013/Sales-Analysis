# src/main.py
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
import time
from sklearn.metrics import mean_absolute_error

# helper to be robust if model.predict returns Surprise Prediction or raw float
def _get_pred_value(pred_obj):
    if hasattr(pred_obj, "est"):
        return float(pred_obj.est)
    else:
        return float(pred_obj)

# ================================================================
# Ranking Metrics: Precision@5 & Recall@5 for CBF
# ================================================================
def precision_recall_at_k(cbf_model, train_df, test_df, k=5):
    test_users = test_df['CUSTOMERNAME'].unique()
    precisions, recalls = [], []

    for user in test_users:
        true_items = set(test_df[test_df['CUSTOMERNAME'] == user]['PRODUCTCODE'])
        if not true_items:
            continue

        history = train_df[train_df['CUSTOMERNAME'] == user]['PRODUCTCODE'].tolist()
        if not history:
            continue

        try:
            recommended = cbf_model.recommend(history, top_k=k)
        except Exception:
            continue

        hits = len(set(recommended) & true_items)
        precisions.append(hits / k)
        recalls.append(hits / len(true_items))

    return np.mean(precisions) if precisions else 0.0, np.mean(recalls) if recalls else 0.0

# ================================
# Top 5 Recommendations + Scores (per user)
# ================================
def get_top_recommendations(model, user, train_df, item_features, top_k=5, model_name="", uucf_model=None, svd_model=None):
    history = get_user_history(train_df, user)
    all_items = item_features['PRODUCTCODE'].unique()

    if model_name == "CBF":
        # content-based returns list of top items and we compute scores via cosine for display
        recs = model.recommend(history, top_k=top_k)
        # Compute cosine profile scores for returned items (if possible)
        item_matrix = item_features.drop('PRODUCTCODE', axis=1).values
        profile_indices = [int(item_features[item_features['PRODUCTCODE'] == item].index[0]) for item in history if item in item_features['PRODUCTCODE'].values]
        if profile_indices:
            profile = np.mean([item_matrix[i] for i in profile_indices], axis=0)
            scores_array = cosine_similarity([profile], item_matrix)[0]
            scores_dict = {item_features.iloc[i]['PRODUCTCODE']: scores_array[i] for i in range(len(item_features))}
            filtered_scores = {item: scores_dict.get(item, 0) for item in recs}
            scores = [filtered_scores[item] for item in recs]
        else:
            scores = [0.9 - 0.1 * i for i in range(len(recs))]
        return recs, scores

    else:
        pred_scores = {}
        for item in all_items:
            if item in history:
                continue
            try:
                if model_name == "UUCF":
                    pred_obj = model.predict(user, item)
                    pred = _get_pred_value(pred_obj)
                elif model_name == "SVD":
                    pred_obj = model.predict(user, item)
                    pred = _get_pred_value(pred_obj)
                elif model_name == "Hybrid":
                    p1 = uucf_model.predict(user, item)
                    p2 = svd_model.predict(user, item)
                    pred = 0.7 * _get_pred_value(p1) + 0.3 * _get_pred_value(p2)
                else:
                    pred = 0.0
            except Exception:
                pred = 0.0
            pred_scores[item] = max(0.0, pred)
        top_items = sorted(pred_scores, key=pred_scores.get, reverse=True)[:top_k]
        scores = [pred_scores[item] for item in top_items]
        return top_items, scores

def plot_recommendations(model_name, recs, scores, user):
    os.makedirs("results", exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ranks = range(1, len(recs) + 1)
    bars = ax.bar(ranks, scores, color='skyblue', alpha=0.7)
    ax.set_xlabel('Rank')
    ax.set_ylabel('Recommendation Score')
    ax.set_title(f'Top {len(recs)} Recommendations for {user} - {model_name}')
    ax.set_xticks(ranks)
    ax.set_xticklabels([f'{r[:12]}...' for r in recs], rotation=45, ha='right')

    for bar, score in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + max(scores)*0.01,
                f'{score:.2f}', ha='center', va='bottom')

    plt.tight_layout()
    path = f"results/{model_name}_top5_plot.png"
    plt.savefig(path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved: {path}")

# ================================================================
# Product-line recommendation for ALL MODELS (with graphs)
# ================================================================
def plot_productline_recommendations(algorithm, items, scores, product_line):
    os.makedirs("results/productline", exist_ok=True)
    plt.figure(figsize=(10, 5))
    ranks = range(1, len(items) + 1)
    plt.bar(ranks, scores, alpha=0.75)
    plt.xticks(ranks, [f"{p[:12]}..." for p in items], rotation=45, ha="right")
    plt.xlabel("Product")
    plt.ylabel("Score")
    plt.title(f"Top {len(items)} {algorithm} Recommendations for Product Line: {product_line}")
    filename = f"results/productline/{algorithm}_{product_line.replace(' ', '_')}.png"
    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    plt.close()
    print(f"Graph saved → {filename}")

def recommend_by_product_line_all_models(df, product_line, train, cbf, uucf, svd, top_k=5):
    filtered_df = df[df['STATUS'] == 'Shipped'].copy()
    pl_df = filtered_df[filtered_df['PRODUCTLINE'].str.lower() == product_line.lower()]

    if pl_df.empty:
        print(f"\nNo records found for product line: {product_line}")
        print("Available product lines:", df['PRODUCTLINE'].unique().tolist())
        return None

    items = pl_df['PRODUCTCODE'].unique()
    sample_user = train['CUSTOMERNAME'].iloc[0] if len(train)>0 else None

    print(f"\n===== Top {top_k} Recommendations for Product Line: {product_line} =====")
    results_dict = {}

    # 1) CBF
    try:
        cbf_scores = {item: cbf.score_item_in_group(item, items) for item in items}
        cbf_top = sorted(cbf_scores, key=cbf_scores.get, reverse=True)[:top_k]
        
    except Exception:
        cbf_top = []
    print("\n--- CBF ---")

    cbf_scores = {}
    for item in items:
        try:
            cbf_scores[item] = cbf.score_item_in_group(item, items)
        except Exception as e:
            print(f"CBF ERROR for item {item}: {e}")
            cbf_scores[item] = 0  # fallback score
    
    cbf_top = sorted(cbf_scores, key=cbf_scores.get, reverse=True)[:top_k]
    
    print(f"Top {len(cbf_top)} Products: {cbf_top}")
    
    if cbf_top:
        plot_productline_recommendations(
            "CBF",
            cbf_top,
            [cbf_scores[i] for i in cbf_top],
            product_line
    )
    else:
        print("CBF produced no recommendations — check above errors.")


    # 2) UUCF
    uucf_top = []
    if sample_user is not None:
        uucf_scores = {}
        for item in items:
            try:
                pval = uucf.predict(sample_user, item)
                uucf_scores[item] = _get_pred_value(pval)
            except Exception:
                uucf_scores[item] = 0.0
        uucf_top = sorted(uucf_scores, key=uucf_scores.get, reverse=True)[:top_k]
    print("\n--- UUCF ---")
    print(f"Top {len(uucf_top)} Products: {uucf_top}")
    if uucf_top:
        plot_productline_recommendations("UUCF", uucf_top, [uucf_scores[i] for i in uucf_top], product_line)
    results_dict["UUCF"] = uucf_top

    # 3) SVD
    svd_top = []
    if sample_user is not None:
        svd_scores = {}
        for item in items:
            try:
                pval = svd.predict(sample_user, item)
                svd_scores[item] = _get_pred_value(pval)
            except Exception:
                svd_scores[item] = 0.0
        svd_top = sorted(svd_scores, key=svd_scores.get, reverse=True)[:top_k]
    print("\n--- SVD ---")
    print(f"Top {len(svd_top)} Products: {svd_top}")
    if svd_top:
        plot_productline_recommendations("SVD", svd_top, [svd_scores[i] for i in svd_top], product_line)
    results_dict["SVD"] = svd_top

    # 4) Hybrid
    hybrid_top = []
    if sample_user is not None:
        hybrid_scores = {}
        for item in items:
            try:
                p1 = uucf.predict(sample_user, item)
                p2 = svd.predict(sample_user, item)
                hybrid_scores[item] = 0.7 * _get_pred_value(p1) + 0.3 * _get_pred_value(p2)
            except Exception:
                hybrid_scores[item] = 0.0
        hybrid_top = sorted(hybrid_scores, key=hybrid_scores.get, reverse=True)[:top_k]
    print("\n--- Hybrid (70% UUCF + 30% SVD) ---")
    print(f"Top {len(hybrid_top)} Products: {hybrid_top}")
    if hybrid_top:
        plot_productline_recommendations("Hybrid", hybrid_top, [hybrid_scores[i] for i in hybrid_top], product_line)
    results_dict["Hybrid"] = hybrid_top

    return results_dict

# ================================================================
# Evaluation Function (robust)
# ================================================================
def evaluate(model, test_df, name):
    actual = []
    predicted = []
    start = time.time()

    for u, i, true in zip(test_df['CUSTOMERNAME'], test_df['PRODUCTCODE'], test_df['rating']):
        try:
            pred_obj = model.predict(u, i)
            pred = _get_pred_value(pred_obj)
        except Exception:
            pred = 0.0
        predicted.append(pred)
        actual.append(float(true))

    rmse = np.sqrt(mean_squared_error := np.mean((np.array(actual) - np.array(predicted))**2))
    mae = mean_absolute_error(actual, predicted)
    runtime = time.time() - start

    print(f"{name:30} RMSE: {rmse:6.4f} | MAE: {mae:6.4f} | Time: {runtime:.2f}s")
    return {'Model': name, 'RMSE': round(rmse, 4), 'MAE': round(mae, 4), 'Time (s)': round(runtime, 2)}

# ================================================================
# Plot Overall Results
# ================================================================
def plot_results(results_df):
    plt.figure(figsize=(10, 6))
    df_melted = results_df.melt(id_vars='Model', value_vars=['RMSE', 'MAE'], var_name='Metric', value_name='Value')
    sns.barplot(data=df_melted, x='Model', y='Value', hue='Metric', palette='viridis')
    plt.title('Recommendation Algorithms Performance Comparison', fontsize=16)
    plt.ylabel('Error Value')
    plt.xlabel('Model')
    plt.xticks(rotation=15)
    plt.legend(title='Metric')
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/performance_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Overall performance plot saved: results/performance_comparison.png")

# ================================================================
# Main Execution
# ================================================================
def main():
    print("DS8001 Final Project — Nishi Patel & Avi Patel\n")

    df = load_data()
    interactions = create_interactions(df)
    item_features = create_item_features(df)
    train, test = split_train_test(interactions)

    print("Building models...")
    cbf = ContentBasedRecommender(item_features)
    uucf = UserUserCF(k=15).fit(train)
    svd = SVDRecommender(n_factors=40).fit(train)

    print("\n" + "=" * 80)
    print("FINAL RESULTS")
    print("=" * 80)

    results = []
    results.append(evaluate(uucf, test, "User-User CF (UUCF)"))
    results.append(evaluate(svd, test, "SVD (Matrix Factorization)"))

    class HybridModel:
        def predict(self, u, i):
            return 0.7 * uucf.predict(u, i) + 0.3 * svd.predict(u, i)

    results.append(evaluate(HybridModel(), test, "Hybrid (70% UUCF + 30% SVD)"))

    # Save evaluation
    os.makedirs("results", exist_ok=True)
    results_df = pd.DataFrame(results)
    results_df.to_csv("results/final_results.csv", index=False)
    print("\nResults saved → results/final_results.csv")

    # Ranking metrics for CBF
    print("\nContent-Based Filtering Ranking Metrics")
    p5, r5 = precision_recall_at_k(cbf, train, test)
    print(f"Precision@5 : {p5:.4f}")
    print(f"Recall@5    : {r5:.4f}")
    print(f"F1@5        : {2*p5*r5/(p5+r5):.4f}" if (p5+r5) else "F1@5        : 0.0000")

    # Plot performance
    plot_results(results_df)

    # Top 5 Recommendations + Per-Algorithm Graphs for a sample user
    print("\n" + "=" * 80)
    print("TOP 5 RECOMMENDATIONS FOR 'Euro Shopping Channel'")
    print("=" * 80)
    sample_user = 'Euro Shopping Channel'

    recs_cbf, scores_cbf = get_top_recommendations(cbf, sample_user, train, item_features, model_name="CBF")
    print(f"\n--- CBF ---\nTop 5 Products: {recs_cbf}\nScores: {scores_cbf}")
    if recs_cbf:
        plot_recommendations("CBF", recs_cbf, scores_cbf, sample_user)

    recs_uucf, scores_uucf = get_top_recommendations(uucf, sample_user, train, item_features, model_name="UUCF")
    print(f"\n--- UUCF ---\nTop 5 Products: {recs_uucf}\nScores: {scores_uucf}")
    if recs_uucf:
        plot_recommendations("UUCF", recs_uucf, scores_uucf, sample_user)

    recs_svd, scores_svd = get_top_recommendations(svd, sample_user, train, item_features, model_name="SVD")
    print(f"\n--- SVD ---\nTop 5 Products: {recs_svd}\nScores: {scores_svd}")
    if recs_svd:
        plot_recommendations("SVD", recs_svd, scores_svd, sample_user)

    recs_hybrid, scores_hybrid = get_top_recommendations(None, sample_user, train, item_features, top_k=5, model_name="Hybrid", uucf_model=uucf, svd_model=svd)
    print(f"\n--- Hybrid ---\nTop 5 Products: {recs_hybrid}\nScores: {scores_hybrid}")
    if recs_hybrid:
        plot_recommendations("Hybrid", recs_hybrid, scores_hybrid, sample_user)

    # Summary CSV for Top 5 (safe defaults if empty)
    recs_cbf = recs_cbf or []
    recs_uucf = recs_uucf or []
    recs_svd = recs_svd or []
    recs_hybrid = recs_hybrid or []
    scores_cbf = scores_cbf or [0]*5
    scores_uucf = scores_uucf or [0]*5
    scores_svd = scores_svd or [0]*5
    scores_hybrid = scores_hybrid or [0]*5

    summary = pd.DataFrame({
        'Algorithm': ['CBF', 'UUCF', 'SVD', 'Hybrid'],
        'Top5_Products': [', '.join(recs_cbf), ', '.join(recs_uucf), ', '.join(recs_svd), ', '.join(recs_hybrid)],
        'Avg_Score': [np.mean(scores_cbf), np.mean(scores_uucf), np.mean(scores_svd), np.mean(scores_hybrid)]
    })
    summary.to_csv("results/top5_summary.csv", index=False)
    print(f"\nTop 5 summary saved: results/top5_summary.csv")
    print(summary)

    # Interactive: product-line based recommendations (and graphs)
    print("\n" + "=" * 80)
    print("INTERACTIVE RECOMMENDER: Enter a Product Line (e.g., 'Classic Cars')")
    print("=" * 80)
    user_input = input("Product Line: ").strip()
    recommend_by_product_line_all_models(df, user_input, train, cbf, uucf, svd)


if __name__ == "__main__":
    main()
