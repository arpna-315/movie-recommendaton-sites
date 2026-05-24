import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os

# Load extended dataset
movies = pd.read_csv("movies_extended.csv")

# Keep only necessary columns
movies = movies[['title', 'description']]

# Create tags by combining title and description
movies['tags'] = movies['title'] + " " + movies['description']

# Feature extraction using CountVectorizer
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(movies['tags']).toarray()

# Calculate similarity matrix
similarity = cosine_similarity(vectors)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save the updated pickles
pickle.dump(movies, open("models/movies.pkl", "wb"))
pickle.dump(similarity, open("models/similarity.pkl", "wb"))

print("✅ Pickle files updated: models/movies.pkl, models/similarity.pkl")

