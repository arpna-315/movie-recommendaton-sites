from flask import Flask, render_template, request
import pickle

app = Flask(__name__)

# Load updated movies dataframe and similarity matrix from models folder
movies = pickle.load(open("models/movies.pkl", "rb"))
similarity = pickle.load(open("models/similarity.pkl", "rb"))

# Get movie list for dropdown
movie_list = movies["title"].values

def recommend(movie):
    if movie not in movies["title"].values:
        return []
    idx = movies[movies["title"] == movie].index[0]
    distances = list(enumerate(similarity[idx]))
    # Sort movies by similarity score, excluding the movie itself
    sorted_movies = sorted(distances, key=lambda x: x[1], reverse=True)[1:]
    recommended_titles = []
    seen = set()
    for i, _ in sorted_movies:
        title = movies.iloc[i].title
        if title not in seen:
            recommended_titles.append(title)
            seen.add(title)
        if len(recommended_titles) == 5:
            break
    return recommended_titles

@app.route("/")
def index():
    return render_template("index.html", movies=movie_list)

@app.route("/recommend", methods=["POST"])
def recommend_movies():
    movie = request.form.get("movie")
    recommendations = recommend(movie)
    return render_template("recommend.html", movie=movie, recommendations=recommendations)

if __name__ == "__main__":
    app.run(debug=True)
