from flask import Flask, render_template, request
import pandas as pd
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# ---------------- DATA LOADING ----------------
movies_data = pd.read_csv("IMDB-Movie-Dataset(2023-1951).csv")

selected_features = ['director', 'genre', 'cast', 'movie_name', 'overview']

for feature in selected_features:
    movies_data[feature] = movies_data[feature].fillna("")

combined_features = (
    movies_data['movie_name'] + " " +
    movies_data['genre'] + " " +
    movies_data['overview'] + " " +
    movies_data['cast'] + " " +
    movies_data['director']
)

vectorizer = TfidfVectorizer()
feature_vectors = vectorizer.fit_transform(combined_features)

similarity = cosine_similarity(feature_vectors)

list_of_all_titles = movies_data['movie_name'].tolist()

# ---------------- RECOMMEND FUNCTION ----------------
def recommend_movies(movie_name):
    find_close_match = difflib.get_close_matches(movie_name, list_of_all_titles)

    if not find_close_match:
        return []

    close_match = find_close_match[0]

    index_of_the_movie = movies_data[movies_data.movie_name == close_match].index[0]

    similarity_score = list(enumerate(similarity[index_of_the_movie]))

    sorted_similar_movies = sorted(similarity_score, key=lambda x: x[1], reverse=True)

    recommendations = []
    for movie in sorted_similar_movies[1:31]:
        index = movie[0]
        title_from_index = movies_data.iloc[index]['movie_name']
        recommendations.append(title_from_index)

    return recommendations

# ---------------- ROUTES ----------------

@app.route("/", methods=["GET", "POST"])
def index():
    recommendations = []
    movie_name = ""

    if request.method == "POST":
        movie_name = request.form["movie"]
        recommendations = recommend_movies(movie_name)

    return render_template("index.html",
                           movie_name=movie_name,
                           recommendations=recommendations)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)

