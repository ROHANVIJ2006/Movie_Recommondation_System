from flask import Flask, request, render_template
import pickle
import pandas as pd
from difflib import get_close_matches

app = Flask(__name__)

new_df = pickle.load(open('movie_list.pkl', 'rb'))
similarity = pickle.load(open('similarity.pkl', 'rb'))

def recommend(movie):
    movie = movie.lower()
    all_titles = new_df['title'].str.lower().tolist()
    close_match = get_close_matches(movie, all_titles, n=1)
    if not close_match:
        return ["Movie not found. Please try a different title."]
    idx = new_df[new_df['title'].str.lower() == close_match[0]].index[0]
    distances = similarity[idx]
    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
    return [new_df.iloc[i[0]].title for i in movie_list]

@app.route('/', methods=['GET', 'POST'])
def index():
    recommended_movies = []
    if request.method == 'POST':
        movie = request.form.get('movie')
        recommended_movies = recommend(movie)
    return render_template('index.html', recommended_movies=recommended_movies)

if __name__ == '__main__':
    app.run(debug=True)
