import pandas as pd
import numpy as np
import re
import string
import tensorflow as tf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.layers import TextVectorization, Embedding, GlobalAveragePooling1D, Dense, Dropout
from tensorflow.keras.models import Sequential

# ==========================================
# 1. DATA PREPARATION
# ==========================================
def clean_text(text):
    """Cleans lyrics: removes punctuation, lowercases, and collapses spaces."""
    if not isinstance(text, str): return ""
    text = text.lower()
    text = re.sub(f"[{re.escape(string.punctuation)}]", "", text)
    text = text.replace('\n', ' ')
    text = re.sub(r'\s+', ' ', text).strip()
    return text

print("Step 1: Loading Data...")
try:
    df = pd.read_csv('Spotify Million Song Dataset_exported.csv')
    df = df.dropna(subset=['text'])
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Filter: Keep artists with at least 5 songs
    artist_counts = df['artist'].value_counts()
    valid_artists = artist_counts[artist_counts >= 5].index
    df = df[df['artist'].isin(valid_artists)].copy()
    
    print(f"   - Training on {len(df)} songs across {len(valid_artists)} artists.")
except FileNotFoundError:
    print("❌ Error: Dataset not found.")
    exit()

# ==========================================
# 2. SEARCH ENGINE (EXACT MATCH - MULTI)
# ==========================================
print("\nStep 2: Building Search Engine...")
# We prepare lists for fast iteration
song_titles = df['song'].values
artists = df['artist'].values
texts = df['cleaned_text'].tolist()

def search_exact(query):
    """Finds ALL songs that contain the query snippet."""
    query_clean = clean_text(query)
    matches = []
    
    # Check every song for the snippet
    for idx, lyric in enumerate(texts):
        if query_clean in lyric:
            matches.append({
                'song': song_titles[idx], 
                'artist': artists[idx]
            })
    return matches

# ==========================================
# 3. DEEP LEARNING MODEL (ARTIST CLASSIFIER)
# ==========================================
print("\nStep 3: Training Deep Learning Model (Full Power)...")

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(df['artist'])
num_classes = len(label_encoder.classes_)

X_train = tf.constant(df['cleaned_text'].tolist())
y_train = tf.constant(y_encoded)

# High-Capacity Model
vectorize_layer = TextVectorization(max_tokens=20000, output_mode='int', output_sequence_length=150)
vectorize_layer.adapt(X_train)

model = Sequential([
    vectorize_layer,
    Embedding(input_dim=20000, output_dim=256),
    GlobalAveragePooling1D(),
    Dense(256, activation='relu'),
    Dropout(0.3),
    Dense(num_classes, activation='softmax')
])

model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Train
history = model.fit(X_train, y_train, epochs=15, batch_size=64, verbose=1)

# ==========================================
# 4. PREDICTION SYSTEM
# ==========================================
def identify_song_and_artist(snippet):
    print(f"\n🔎 Analyzing Snippet: '{snippet}'")
    
    # 1. Exact Search (Find ALL matches)
    exact_matches = search_exact(snippet)
    
    # 2. AI Prediction
    pred_probs = model.predict(tf.constant([clean_text(snippet)]), verbose=0)[0]
    top_3_indices = pred_probs.argsort()[-3:][::-1]
    top_3_artists = label_encoder.inverse_transform(top_3_indices)
    top_3_conf = pred_probs[top_3_indices]
    
    print("-" * 50)
    
    # --- DISPLAY LOGIC ---
    if exact_matches:
        print(f"✅ VERIFIED MATCHES FOUND ({len(exact_matches)}):")
        # Use a set to avoid duplicates
        seen = set()
        count = 1
        for match in exact_matches:
            unique_id = (match['song'], match['artist'])
            if unique_id not in seen:
                print(f"   {count}. 🎵 '{match['song']}' - 🎤 {match['artist']}")
                seen.add(unique_id)
                count += 1
    else:
        print(f"❓ No Exact Match in Database.")
    
    print("-" * 50)
    print(f"🧠 Neural Network Analysis (Style Prediction):")
    for i in range(3):
        # Check if AI prediction matches ANY of the exact search artists
        marker = ""
        if exact_matches:
            for m in exact_matches:
                if top_3_artists[i] == m['artist']:
                    marker = "⬅️ (Matches Search)"
        
        print(f"   {i+1}. {top_3_artists[i]} ({top_3_conf[i]:.1%}) {marker}")
    print("-" * 50)

# ==========================================
# 5. TEST LOOP
# ==========================================
if __name__ == "__main__":
    while True:
        user_input = input("\nEnter lyrics snippet (or 'exit'): ")
        if user_input.lower() == 'exit': break
        identify_song_and_artist(user_input)