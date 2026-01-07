# plots/plot_results.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def plot_results(csv_path="results/final_results.csv"):
    df = pd.read_csv(csv_path)
    plt.figure(figsize=(10, 6))
    df_melted = df.melt(id_vars='Model', value_vars=['RMSE', 'MAE'], var_name='Metric', value_name='Value')
    sns.barplot(data=df_melted, x='Model', y='Value', hue='Metric', palette='viridis')
    plt.title('Recommendation Algorithms Performance Comparison', fontsize=16)
    plt.ylabel('Error')
    plt.xlabel('Model')
    plt.xticks(rotation=15)
    plt.legend(title='Metric')
    plt.tight_layout()
    os.makedirs("results", exist_ok=True)
    plt.savefig("results/performance_comparison.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("Plot saved: results/performance_comparison.png")