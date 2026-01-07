# src/preprocess.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'sales_data_sample.csv')

def load_data():
    """Load and filter only shipped orders"""
    df = pd.read_csv(DATA_PATH, encoding='cp1252')
    print(f"Raw data: {df.shape[0]} rows, {df.shape[1]} columns")
    df = df[df['STATUS'] == 'Shipped'].copy()
    print(f"After filtering Shipped: {df.shape[0]} rows")
    return df

def create_interactions(df):
    interactions = df.groupby(['CUSTOMERNAME', 'PRODUCTCODE']).agg({
        'QUANTITYORDERED': 'count'   
    }).reset_index()
    interactions = interactions.rename(columns={'QUANTITYORDERED': 'rating'})
    
    interactions['rating'] = interactions['rating'].clip(upper=10)  # max 10 purchases
    interactions['rating'] = interactions['rating'].astype(float)
    
    print(f"Created {len(interactions)} user-item interactions (implicit feedback)")
    return interactions

def create_item_features(df):
    item_features = df.groupby('PRODUCTCODE').agg({
        'PRICEEACH': 'mean',
        'QTR_ID': 'mean',
        'MONTH_ID': 'mean',
        'YEAR_ID': 'mean'
    }).reset_index()
    item_features = pd.get_dummies(item_features, columns=['QTR_ID', 'MONTH_ID', 'YEAR_ID'])
    return item_features

def split_train_test(interactions, test_size=0.2, random_state=42):
    """Random split (can later do time-based)"""
    train, test = train_test_split(
        interactions,
        test_size=test_size,
        random_state=random_state
    )
    print(f"Train: {train.shape[0]}, Test: {test.shape[0]}")
    return train, test

def get_user_history(interactions, user_id):
    """Get list of items purchased by a user"""
    return interactions[interactions['CUSTOMERNAME'] == user_id]['PRODUCTCODE'].tolist()