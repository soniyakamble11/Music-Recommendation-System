# src/recommend.py
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

def recommend_on_the_fly(song_name, df, features, top_n=5):
    """
    Recommend songs similar to a given song based on feature similarity
    """
    if song_name not in df['Song name'].values:
        return f"Song '{song_name}' not found in dataset."

    # Feature matrix
    X = df[features].values
    similarity = cosine_similarity(X)

    # Find index of input song
    idx = df[df['Song name'] == song_name].index[0]

    # Similarity scores
    sim_scores = list(enumerate(similarity[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

    rec_indices = [i[0] for i in sim_scores]

    return df.iloc[rec_indices][['Song name', 'Singer']]
