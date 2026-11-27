import streamlit as st

from data_loader import load_data
from models import Engine

st.set_page_config(page_title="MovieMatch", page_icon="🎬", layout="wide")


@st.cache_resource
def get_engine():
    movies, ratings = load_data()
    return Engine(movies, ratings).fit(), ratings


eng, ratings = get_engine()
titles = sorted(eng.movies["title"].tolist())

st.title("🎬 MovieMatch")
st.caption("A hybrid movie recommender: content + collaborative filtering + SVD")

tab1, tab2, tab3 = st.tabs(["Similar movies", "New user", "Existing user"])

with tab1:
    pick = st.selectbox("Pick a movie", titles, key="similar")
    n = st.slider("How many?", 5, 20, 10, key="n1")
    st.dataframe(eng.similar(pick, n), use_container_width=True)

with tab2:
    st.write("Choose a few movies you like. This solves the cold-start problem.")
    liked = st.multiselect("Movies you like", titles)
    n2 = st.slider("How many?", 5, 20, 10, key="n2")
    if liked:
        st.dataframe(eng.from_titles(liked, n2), use_container_width=True)

with tab3:
    uid = st.selectbox("User ID", eng.users.tolist())
    method = st.radio("Model", list(Engine.METHODS), index=4, horizontal=True)
    n3 = st.slider("How many?", 5, 20, 10, key="n3")
    left, right = st.columns(2)
    with left:
        st.subheader("Recommended")
        st.dataframe(eng.recommend(uid, method, n3), use_container_width=True)
    with right:
        st.subheader("Highest rated by this user")
        top = (
            ratings[ratings["userId"] == uid]
            .sort_values("rating", ascending=False)
            .head(10)
            .merge(eng.movies[["movieId", "title"]], on="movieId")[["title", "rating"]]
        )
        st.dataframe(top, use_container_width=True)