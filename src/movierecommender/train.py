from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split

from .data import load_dataset
from .model import MAX_RATING, MIN_RATING, ItemKNNModel, build_candidates, group_indices


def encode(ratings, movies):
    user_ids = np.sort(ratings["userId"].unique())
    movie_ids = movies["movieId"].to_numpy()
    user_idx = pd.Index(user_ids).get_indexer(ratings["userId"])
    item_idx = pd.Index(movie_ids).get_indexer(ratings["movieId"])
    return user_ids, movie_ids, user_idx, item_idx, ratings["rating"].to_numpy(dtype=float)


def predict_pairs(model, train_users, train_items, train_ratings, query_users, query_items, n_users) -> np.ndarray:
    train_groups = group_indices(train_users, n_users)
    query_groups = group_indices(query_users, n_users)
    predictions = np.empty(len(query_users))
    for u in range(n_users):
        query = query_groups[u]
        if len(query) == 0:
            continue
        history = train_groups[u]
        scores = model.score_user(train_items[history], train_ratings[history])
        predictions[query] = scores[query_items[query]]
    return np.clip(predictions, MIN_RATING, MAX_RATING)


def ranking_metrics(model, train_users, train_items, train_ratings, test_users, test_items, test_ratings, n_users, top_k, relevant_rating) -> dict:
    train_groups = group_indices(train_users, n_users)
    test_groups = group_indices(test_users, n_users)
    precisions, recalls = [], []
    for u in range(n_users):
        relevant = set(test_items[test_groups[u]][test_ratings[test_groups[u]] >= relevant_rating].tolist())
        if not relevant:
            continue
        history = train_groups[u]
        scores = model.score_user(train_items[history], train_ratings[history]).astype(float)
        scores[train_items[history]] = -np.inf
        top = np.argsort(-scores, kind="stable")[:top_k]
        hits = len(relevant.intersection(top.tolist()))
        precisions.append(hits / top_k)
        recalls.append(hits / len(relevant))
    return {
        f"precision_at_{top_k}": float(np.mean(precisions)) if precisions else 0.0,
        f"recall_at_{top_k}": float(np.mean(recalls)) if recalls else 0.0,
        "users_ranked": len(precisions),
    }


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def train(ratings_path, movies_path, out_dir, model_file_name, metrics_file_name, test_size=0.2, cv_folds=5, seed=42, top_k=10, relevant_rating=4.0):
    out_dir = Path(out_dir)
    ratings, movies = load_dataset(ratings_path, movies_path)
    user_ids, movie_ids, users, items, values = encode(ratings, movies)
    n_users, n_items = len(user_ids), len(movie_ids)

    train_rows, test_rows = train_test_split(np.arange(len(values)), test_size=test_size, random_state=seed)

    cv = KFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    cv_results = {}
    for name in build_candidates(seed):
        fold_rmse, fold_mae = [], []
        for fit_part, val_part in cv.split(train_rows):
            fit_rows, val_rows = train_rows[fit_part], train_rows[val_part]
            model = build_candidates(seed)[name].fit(users[fit_rows], items[fit_rows], values[fit_rows], n_users, n_items)
            pred = predict_pairs(model, users[fit_rows], items[fit_rows], values[fit_rows], users[val_rows], items[val_rows], n_users)
            fold_rmse.append(rmse(values[val_rows], pred))
            fold_mae.append(mae(values[val_rows], pred))
        cv_results[name] = {"rmse": float(np.mean(fold_rmse)), "mae": float(np.mean(fold_mae))}
    best_name = min(cv_results, key=lambda n: cv_results[n]["rmse"])

    candidate = build_candidates(seed)[best_name].fit(users[train_rows], items[train_rows], values[train_rows], n_users, n_items)
    pred = predict_pairs(candidate, users[train_rows], items[train_rows], values[train_rows], users[test_rows], items[test_rows], n_users)
    test_results = {
        "rmse": rmse(values[test_rows], pred),
        "mae": mae(values[test_rows], pred),
        **ranking_metrics(candidate, users[train_rows], items[train_rows], values[train_rows],
                          users[test_rows], items[test_rows], values[test_rows], n_users, top_k, relevant_rating),
    }

    final = build_candidates(seed)[best_name].fit(users, items, values, n_users, n_items)
    if isinstance(final, ItemKNNModel):
        similarity = final.similarity_
    else:
        similarity = ItemKNNModel().fit(users, items, values, n_users, n_items).similarity_

    metrics = {
        "model": best_name,
        "data": {
            "ratings_after_cleaning": int(len(values)),
            "users": int(n_users),
            "movies": int(n_items),
            "train_size": int(len(train_rows)),
            "test_size": int(len(test_rows)),
        },
        "cross_validation_on_train": cv_results,
        "test": test_results,
        "note": "Test scores come from the model trained on the train part only. "
                "The saved model was retrained on all data, so it has no held-out score. "
                f"Ranking metrics count a test movie as relevant when its rating is at least {relevant_rating}.",
    }

    bundle = {
        "model": final,
        "model_name": best_name,
        "user_ids": user_ids,
        "movie_ids": movie_ids,
        "titles": movies["title"].to_numpy(),
        "genres": movies["genres"].to_numpy(),
        "rating_users": users,
        "rating_items": items,
        "rating_values": values,
        "similarity": similarity,
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / model_file_name)
    (out_dir / metrics_file_name).write_text(json.dumps(metrics, indent=2))


def main(argv) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratings", required=True)
    parser.add_argument("--movies", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--model-file-name", type=str, required=True)
    parser.add_argument("--metrics-file-name", required=True)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--relevant-rating", type=float, default=4.0)
    args = parser.parse_args(argv)
    train(args.ratings, args.movies, args.out_dir, args.model_file_name, args.metrics_file_name,
          args.test_size, args.cv_folds, args.seed, args.top_k, args.relevant_rating)
