import numpy as np

def precision_recall_at_k(cbf_model, train_df, test_df, k=5):
    test_users = test_df['CUSTOMERNAME'].unique()
    precisions = []
    recalls = []
    
    for user in test_users:
        true_items = set(test_df[test_df['CUSTOMERNAME'] == user]['PRODUCTCODE'])
        if not true_items:
            continue
        history = train_df[train_df['CUSTOMERNAME'] == user]['PRODUCTCODE'].tolist()
        if not history:
            continue
        
        try:
            recommended = cbf_model.recommend(history, top_k=k)
        except:
            continue
        
        hits = len(set(recommended) & true_items)
        precisions.append(hits / k)
        recalls.append(hits / len(true_items))
    
    return np.mean(precisions) if precisions else 0.0, np.mean(recalls) if recalls else 0.0