import numpy as np

import pandas as pd

from scipy.sparse import csc_matrix

from sklearn.neighbors import NearestNeighbors

import streamlit

streamlit.title("🎥Movie Recommendation System Using Knn")

Movies=pd.read_csv("movies.csv")

Ratings=pd.read_csv("ratings.csv")

# Merge ratings and movies
small_ratings=Ratings.sample(300000,random_state=42)
movie_data=pd.merge(small_ratings, Movies, on="movieId")

# Here we use top 1000 movies only

popular_movies=movie_data["title"].value_counts().head(1000).index
filtered_data=movie_data[movie_data["title"].isin(popular_movies)]

#movie matrix

movie_matrix=filtered_data.pivot_table(index="title",columns="userId",values="rating",aggfunc="mean").fillna(0)

movie_sparse = csc_matrix(movie_matrix.values)

model = NearestNeighbors(metric="cosine",algorithm="brute")

model.fit(movie_sparse)

streamlit.subheader("Find Similar movies")

selected_movie=streamlit.selectbox("Select the movie",movie_matrix.index)

if streamlit.button("Recommend"):

    movie_index= movie_matrix.index.get_loc(selected_movie)
    
    distance , indices = model.kneighbors(movie_sparse[movie_index],n_neighbors=6)

    streamlit.write(f"Similar Movies to your {selected_movie}")

    for i in range (1,len(distance.flatten())):
        
        streamlit.write(f"{i}: {movie_matrix.index[indices.flatten()[i]]}")