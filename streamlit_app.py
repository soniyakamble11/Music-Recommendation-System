import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics.pairwise import cosine_similarity
from datetime import datetime
import sqlite3

# -------------------------------
# Config
# -------------------------------
st.set_page_config(page_title="🎵 Spotify Recommendations & Liked Songs", layout="wide")
st.title("🎵 Spotify Recommendations & Liked Songs")
st.markdown('<hr style="border: 1px solid green;">', unsafe_allow_html=True)

# -------------------------------
# Load Spotify Dataset
# -------------------------------
spotify_df = pd.read_csv("data/SpotifyFeatures.csv")
spotify_df['genre'] = spotify_df.get('genre', pd.Series(['Unknown'] * len(spotify_df))).fillna('Unknown')
spotify_df['Singer'] = spotify_df.get('Singer', pd.Series(['Unknown Artist'] * len(spotify_df)))
spotify_df['Song name'] = spotify_df.get('Song name', pd.Series(['Unknown Song'] * len(spotify_df)))

# Encode & scale features
features = ['danceability', 'energy', 'valence', 'tempo', 'acousticness']
for f in features:
    if f not in spotify_df.columns:
        spotify_df[f] = 0
spotify_df[features] = StandardScaler().fit_transform(spotify_df[features])

# -------------------------------
# Database Setup
# -------------------------------
DB_NAME = "music_users.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL
                )""")
    c.execute("""CREATE TABLE IF NOT EXISTS liked_songs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER,
                    song_name TEXT,
                    source TEXT DEFAULT 'Spotify',
                    liked_at TEXT,
                    FOREIGN KEY(user_id) REFERENCES users(id)
                )""")
    conn.commit()
    conn.close()

def get_user_id(username):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT id FROM users WHERE username=?", (username,))
    row = c.fetchone()
    conn.close()
    return row[0] if row else None

def create_user(username):
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("INSERT OR IGNORE INTO users (username) VALUES (?)", (username,))
    conn.commit()
    conn.close()
    return get_user_id(username)

def like_song(username, song_name):
    user_id = get_user_id(username)
    if user_id is None:
        user_id = create_user(username)
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT * FROM liked_songs WHERE user_id=? AND song_name=?", (user_id, song_name))
    if not c.fetchone():
        c.execute("INSERT INTO liked_songs (user_id, song_name, source, liked_at) VALUES (?, ?, ?, ?)",
                  (user_id, song_name, "Spotify", datetime.now().isoformat()))
    conn.commit()
    conn.close()

def get_likes(username):
    user_id = get_user_id(username)
    if user_id is None:
        return []
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    c.execute("SELECT song_name FROM liked_songs WHERE user_id=?", (user_id,))
    songs = [row[0] for row in c.fetchall()]
    conn.close()
    return spotify_df[spotify_df['Song name'].isin(songs)].reset_index(drop=True)

init_db()

# -------------------------------
# Session State
# -------------------------------
if "current_user" not in st.session_state:
    st.session_state.current_user = None
if "liked_index" not in st.session_state:
    st.session_state.liked_index = 0
if "selected_mood" not in st.session_state:
    st.session_state.selected_mood = "All"

# -------------------------------
# User Login
# -------------------------------
st.sidebar.subheader("👤 User Login")
username = st.sidebar.text_input("Enter your username:")

if st.sidebar.button("Login"):
    if username.strip():
        st.session_state.current_user = username.strip()
        create_user(st.session_state.current_user)
        st.success(f"Logged in as {st.session_state.current_user}")
    else:
        st.warning("Please enter a username")

# -------------------------------
# Mood Filter
# -------------------------------
st.sidebar.subheader("🎯 Mood Filter")
st.session_state.selected_mood = st.sidebar.selectbox("Select Mood", ["All", "Happy", "Calm", "Sad", "Party"])

def filter_by_mood(df, mood):
    if mood == "Happy":
        return df[(df['danceability'] > 0.7) & (df['energy'] > 0.6) & (df['valence'] > 0.6)]
    elif mood == "Calm":
        return df[(df['acousticness'] > 0.5) & (df['energy'] < 0.5)]
    elif mood == "Sad":
        return df[(df['valence'] < 0.4) & (df['energy'] < 0.5)]
    elif mood == "Party":
        return df[(df['danceability'] > 0.75) & (df['energy'] > 0.7) & (df['tempo'] > 0.0)]
    else:
        return df

# -------------------------------
# Display Liked Songs with Prev/Next & Playable Links
# -------------------------------
if st.session_state.current_user:
    st.subheader("💖 Your Liked Songs")
    liked_songs = get_likes(st.session_state.current_user)
    
    if liked_songs.empty:
        st.write("No liked songs yet.")
    else:
        idx = st.session_state.liked_index
        song = liked_songs.iloc[idx]
        st.write(f"🎵 **{song['Song name']}** - {song['Singer']} ({song['genre']})")

        # Spotify Embed
        try:
            track_url = song.get('track_href', '')
            if pd.notna(track_url) and "track/" in track_url:
                track_id = track_url.split("track/")[-1].split("?")[0]
                embed_url = f"https://open.spotify.com/embed/track/{track_id}"
                st.components.v1.iframe(embed_url, width=400, height=120)
        except:
            st.warning("Invalid Spotify track URL")

        # Like Button
        if st.button("❤️ Like Again", key=f"like_{idx}"):
            like_song(st.session_state.current_user, song['Song name'])
            st.success(f"{song['Song name']} liked again!")

        # Prev / Next Buttons
        col1, col2 = st.columns([1,1])
        with col1:
            if st.button("⬅️ Prev", key="prev_song") and st.session_state.liked_index > 0:
                st.session_state.liked_index -= 1
                st.rerun()
        with col2:
            if st.button("Next ➡️", key="next_song") and st.session_state.liked_index < len(liked_songs)-1:
                st.session_state.liked_index += 1
                st.rerun()

        # Full list as clickable dataframe
        st.markdown("**All Liked Songs:**")
        st.dataframe(liked_songs[['Song name', 'Singer', 'genre']])
