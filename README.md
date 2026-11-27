# MovieMatch 🎬

A hybrid movie recommendation engine built with Python and scikit-learn.
It compares five approaches on held-out MovieLens ratings: popularity,
content-based filtering (TF-IDF), user-based collaborative filtering,
SVD matrix factorisation and a weighted hybrid.

## Features
- Five recommendation models with a shared evaluation pipeline
- Precision@10, Recall@10 and NDCG@10 comparison
- Cold-start support: pick movies you like and get recommendations
- Interactive Streamlit app

## Tech Stack
Python, pandas, NumPy, SciPy, scikit-learn, Streamlit, Matplotlib

## Dataset
[MovieLens latest small](https://grouplens.org/datasets/movielens/latest/)
by GroupLens. Download it and place the CSV files in `data/ml-latest-small/`.

## Run
pip install -r requirements.txt
python evaluate.py
streamlit run app.py
