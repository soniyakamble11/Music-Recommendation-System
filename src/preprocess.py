# src/preprocess.py
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def load_and_process(file_path):
    """
    Load Spotify dataset and preprocess features
    """
    df = pd.read_csv(file_path)

    # No genre column in this dataset, create dummy
    df['genre'] = 'Unknown'

    # Encode genre
    df['genre_encoded'] = LabelEncoder().fit_transform(df['genre'])

    # Use only the columns available in your dataset
    features = ['genre_encoded', 'danceability', 'energy', 'tempo', 'valence', 'acousticness']

    # Normalize numerical features
    df[features] = StandardScaler().fit_transform(df[features])

    return df, features
