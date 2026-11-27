from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).parent / "data" / "ml-latest-small"


def load_data():
    movies = pd.read_csv(DATA_DIR / "movies.csv")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv")
    tags = pd.read_csv(DATA_DIR / "tags.csv")

    tag_text = (
        tags.groupby("movieId")["tag"]
        .apply(lambda s: " ".join(s.astype(str)))
        .rename("tags")
    )
    movies = movies.merge(tag_text, on="movieId", how="left")
    movies["tags"] = movies["tags"].fillna("")
    movies["genres_clean"] = (
        movies["genres"]
        .str.replace("|", " ", regex=False)
        .str.replace("(no genres listed)", "", regex=False)
    )
    movies["content"] = movies["genres_clean"] + " " + movies["tags"]
    return movies.reset_index(drop=True), ratings