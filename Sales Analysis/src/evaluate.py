# src/evaluate.py
import time
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error

def evaluate_model(model, test_df, model_name=""):
    start_time = time.time()
    
    actual = []
    predicted = []
    
    for _, row in test_df.iterrows():
        user = row['CUSTOMERNAME']
        item = row['PRODUCTCODE']
        true_rating = row['rating']
        
        pred = model.predict(user, item).est
        predicted.append(pred)
        actual.append(true_rating)
    
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mae = mean_absolute_error(actual, predicted)
    runtime = time.time() - start_time
    
    print(f"{model_name}")
    print(f"   RMSE: {rmse:.4f} | MAE: {mae:.4f} | Time: {runtime:.2f}s")
    
    return {
        'Model': model_name,
        'RMSE': round(rmse, 4),
        'MAE': round(mae, 4),
        'Time (s)': round(runtime, 2)
    }