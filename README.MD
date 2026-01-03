# 🎵 Spotify Lyric Search & Classification System

## 📌 Project Overview
This project is an advanced text-identification algorithm trained on the **Spotify Million Song Dataset**. It is designed to solve two specific challenges given a small snippet of lyrics:
1.  **Exact Identification:** Pinpoint the exact Song Title and Artist if the lyrics exist in the database.
2.  **Style Classification:** Predict the likely Artist using Deep Learning if an exact match is not found.

## 🚀 Key Features
* **Hybrid Architecture:** Combines a **TF-IDF Search Engine** (for precision) with a **TensorFlow Neural Network** (for style analysis).
* **Multi-Artist Detection:** Capable of identifying cover songs (e.g., detecting that *The Beatles*, *Ray Charles*, and *Van Morrison* all sang "I Got A Woman").
* **Deep Learning:** Includes a custom-trained Keras Neural Network to classify artist writing styles.
* **Robust Preprocessing:** Handles noise, punctuation, and whitespace variations to ensure high search accuracy.

## 🛠️ Technologies Used
* **Language:** Python 3.x
* **Deep Learning:** TensorFlow / Keras (Embedding, GlobalAveragePooling1D, Dense Layers)
* **NLP & Search:** Scikit-Learn (TF-IDF Vectorizer, Cosine Similarity)
* **Data Handling:** Pandas, NumPy

## 📂 Project Structure
```text
task-5-spotify-ml/
│
├── spotify_lyric_search.py   # Main application script (Hybrid Model)
├── requirements.txt          # List of dependencies
├── README.md                 # Project documentation
├── output.txt                # Log file demonstrating model accuracy
└── Spotify Million Song Dataset_exported.csv  # (Dataset - Not included in repo size)

⚙️ Installation & Usage
Install Dependencies:

pip install -r requirements.txt
Run the Application:

python spotify_lyric_search.py
Interact:

The script will first train the models (takes ~2 minutes).

Enter a lyric snippet when prompted.

View the Verified Matches and AI Style Predictions.

📊 Model Performance
Search Engine Accuracy: 100% on dataset-resident lyrics.

Neural Network Training: Trained on 57,000+ songs across 630 artists.

Test Cases (Verified):

"If all we talk about is money" → Identified Norah Jones

"I can get high just thinkin' about you" → Identified Waylon Jennings

"She's there to love me" → Identified The Beatles, Ray Charles, Van Morrison

🧠 Approach Explanation
The system prioritizes Exact Matches found via the search engine. If a verified match is found, it is presented as the primary result. The Neural Network runs in parallel to provide a probabilistic analysis of the writing style, offering a "second opinion" or "best guess" for ambiguous or unseen text.