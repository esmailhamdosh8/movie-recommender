from __future__ import annotations
from pathlib import Path
import pandas as pd

RATING_COLUMNS = ["userId", "movieId", "rating", "timestamp"]
MOVIE_COLUMNS = ["movieId", "title", "genres"]
MIN_RATING = 0.5
MAX_RATING = 5.0


def _read_csv(path, columns) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset file not found at {path}. Download 'MovieLens Latest Small' from GroupLens and unzip it into data/raw/ (see data/raw/README.md)."
        )

    df = pd.read_csv(path)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Unexpected columns {list(df.columns)} in {path.name}; expected {', '.join(columns)}.")
    return df[columns]


def load_raw(ratings_path, movies_path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return _read_csv(ratings_path, RATING_COLUMNS), _read_csv(movies_path, MOVIE_COLUMNS)


def clean(ratings, movies, min_user_ratings=5, min_movie_ratings=5) -> tuple[pd.DataFrame, pd.DataFrame]:
    movies = movies.copy()
    movies["movieId"] = pd.to_numeric(movies["movieId"], errors="coerce")
    movies = movies.dropna(subset=["movieId", "title"])
    movies["movieId"] = movies["movieId"].astype(int)
    movies["title"] = movies["title"].astype(str).str.strip()
    movies["genres"] = movies["genres"].fillna("(no genres listed)").astype(str).str.strip()
    movies = movies[movies["title"] != ""].drop_duplicates(subset="movieId")

    ratings = ratings.copy()
    for col in RATING_COLUMNS:
        ratings[col] = pd.to_numeric(ratings[col], errors="coerce")
    ratings = ratings.dropna(subset=RATING_COLUMNS)
    ratings = ratings.astype({"userId": int, "movieId": int, "rating": float, "timestamp": int})
    ratings = ratings[ratings["rating"].between(MIN_RATING, MAX_RATING)]
    ratings = ratings[ratings["movieId"].isin(movies["movieId"])]
    ratings = ratings.sort_values("timestamp").drop_duplicates(subset=["userId", "movieId"], keep="last")

    while True:
        user_counts = ratings["userId"].map(ratings["userId"].value_counts())
        movie_counts = ratings["movieId"].map(ratings["movieId"].value_counts())
        keep = (user_counts >= min_user_ratings) & (movie_counts >= min_movie_ratings)
        if keep.all():
            break
        ratings = ratings[keep]

    if ratings.empty:
        raise ValueError("No ratings left after cleaning; lower min_user_ratings or min_movie_ratings.")
    movies = movies[movies["movieId"].isin(ratings["movieId"])]
    return ratings.reset_index(drop=True), movies.sort_values("movieId").reset_index(drop=True)


def load_dataset(ratings_path, movies_path, min_user_ratings=5, min_movie_ratings=5) -> tuple[pd.DataFrame, pd.DataFrame]:
    ratings, movies = load_raw(ratings_path, movies_path)
    return clean(ratings, movies, min_user_ratings, min_movie_ratings)
