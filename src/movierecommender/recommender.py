
from __future__ import annotations

import math
from pathlib import Path
import joblib
import numpy as np

from .model import group_indices



class MovieRecommender:
    MAX_RESULTS = 100
    MIN_RATING = 0.5
    MAX_RATING = 5.0
    def __init__(self, model, movie_ids, titles, genres, user_ratings, similarity, info=None):
        self._model = model
        self._movie_ids = np.asarray(movie_ids)
        self._titles = np.asarray(titles)
        self._genres = np.asarray(genres)
        self._index = {int(m): i for i, m in enumerate(self._movie_ids)}
        self._user_ratings = user_ratings
        self._similarity = similarity.tocsr()
        self.info = info or {}

    @classmethod
    def load(cls, path=None) -> "MovieRecommender":
        model_path = Path(path)
        if not model_path.is_file():
            raise FileNotFoundError(f"No trained model at {model_path}.\n Train one first: python -m movierecommender.train")

        bundle = joblib.load(model_path)
        if not isinstance(bundle, dict) or "model" not in bundle:
            raise ValueError(f"{model_path} is not a movierecommender model file")

        users, items, values = bundle["rating_users"], bundle["rating_items"], bundle["rating_values"]
        groups = group_indices(users, len(bundle["user_ids"]))
        user_ratings = {
            int(user_id): (items[rows], values[rows])
            for user_id, rows in zip(bundle["user_ids"], groups)
        }
        info = {
            "model_name": bundle.get("model_name"),
            "metrics": bundle.get("metrics"),
        }
        return cls(bundle["model"], bundle["movie_ids"], bundle["titles"], bundle["genres"],
                   user_ratings, bundle["similarity"], info=info)

    @property
    def user_ids(self) -> list[int]:
        return sorted(self._user_ratings)

    def recommend(self, user_id, n=10) -> list[dict]:
        n = self._validate_n(n)
        if isinstance(user_id, bool) or not isinstance(user_id, (int, np.integer)):
            raise ValueError(f"user_id must be an integer, got {type(user_id).__name__}")
        if int(user_id) not in self._user_ratings:
            raise ValueError(f"unknown user {user_id}; use recommend_for_ratings for a new user")
        items, ratings = self._user_ratings[int(user_id)]
        return self._top(items, ratings, n)

    def recommend_for_ratings(self, ratings, n=10) -> list[dict]:
        n = self._validate_n(n)
        items, values = self._validate_ratings(ratings)
        return self._top(items, values, n)

    def similar_movies(self, movie_id, n=10) -> list[dict]:
        n = self._validate_n(n)
        i = self._movie_index(movie_id)
        row = self._similarity.getrow(i)
        order = np.argsort(-row.data, kind="stable")[:n]
        return [
            {**self._movie(int(row.indices[j])), "similarity": round(float(row.data[j]), 4)}
            for j in order
        ]

    def movie(self, movie_id) -> dict:
        return self._movie(self._movie_index(movie_id))

    def _top(self, items, ratings, n) -> list[dict]:
        scores = np.asarray(self._model.score_user(items, ratings), dtype=float).copy()
        scores[items] = -np.inf
        top = np.argsort(-scores, kind="stable")[:min(n, int(np.isfinite(scores).sum()))]
        results = []
        for i in top:
            predicted = min(max(float(scores[i]), self.MIN_RATING), self.MAX_RATING)
            results.append({**self._movie(int(i)), "predicted_rating": round(predicted, 2)})
        return results

    def _movie(self, i) -> dict:
        genres = str(self._genres[i])
        return {
            "movie_id": int(self._movie_ids[i]),
            "title": str(self._titles[i]),
            "genres": [] if genres == "(no genres listed)" else genres.split("|"),
        }

    def _movie_index(self, movie_id) -> int:
        if isinstance(movie_id, bool) or not isinstance(movie_id, (int, np.integer)):
            raise ValueError(f"movie_id must be an integer, got {type(movie_id).__name__}")
        if int(movie_id) not in self._index:
            raise ValueError(f"unknown movie {movie_id}")
        return self._index[int(movie_id)]

    def _validate_n(self, n) -> int:
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 1 <= n <= self.MAX_RESULTS:
            raise ValueError(f"n must be an integer from 1 to {self.MAX_RESULTS}")
        return int(n)

    def _validate_ratings(self, ratings):
        if not isinstance(ratings, dict):
            raise ValueError(f"ratings must be a dict of movie_id -> rating, got {type(ratings).__name__}")
        if not ratings:
            raise ValueError("ratings must not be empty")
        items, values = [], []
        for movie_id, rating in ratings.items():
            if isinstance(rating, bool) or not isinstance(rating, (int, float)) or not math.isfinite(rating):
                raise ValueError(f"rating for movie {movie_id} must be a number")
            if not self.MIN_RATING <= rating <= self.MAX_RATING:
                raise ValueError(f"rating for movie {movie_id} must be between {self.MIN_RATING} and {self.MAX_RATING}")
            items.append(self._movie_index(movie_id))
            values.append(float(rating))
        return np.array(items, dtype=int), np.array(values, dtype=float)
