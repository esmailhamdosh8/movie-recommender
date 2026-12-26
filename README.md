# Movie Recommender

A small, end-to-end movie recommender built with classic collaborative filtering on the GroupLens [MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) dataset. It cleans the ratings, compares three rating-prediction models with cross-validation, evaluates the best one on a held-out test set, and exposes a validated `MovieRecommender` class that recommends movies for known users, for new users from a few ratings, and finds similar movies.

## Features

- **Careful data cleaning**: drops rows with missing or non-numeric values and ratings outside 0.5 to 5, keeps only the latest rating when a user rated a movie twice, drops ratings of unknown movies, and keeps users and movies with at least 5 ratings.
- **Bias baseline**: global mean plus regularized user and movie biases, fitted by alternating updates.
- **Three candidate models**, compared fairly with 5-fold cross-validation:
  | Model | Notes |
  |---|---|
  | Baseline | global mean + user bias + movie bias, `reg_user=15`, `reg_item=10` |
  | Item kNN | baseline + weighted residuals of the 30 most similar movies (shrunk cosine similarity) |
  | Matrix factorization | baseline + 20 latent factors fitted with alternating least squares, `reg=0.1` |
- **Leak-free evaluation**: the model is chosen on the training split only; the test split is used once for RMSE, MAE, precision@10 and recall@10. The saved model is then retrained on all data.
- **New users without retraining**: a user's taste is computed on the fly from their ratings, so a website can recommend from a handful of ratings.
- **Safe inference API** with input validation.

## Project structure

```
.
├── src/movierecommender/
│   ├── __init__.py               # exports MovieRecommender
│   ├── data.py                   # load_raw, clean, load_dataset
│   ├── model.py                  # fit_biases, item_similarity, three models, build_candidates
│   ├── train.py                  # train(): CV, model selection, test evaluation, saving
│   └── recommender.py            # MovieRecommender: load, recommend, recommend_for_ratings, similar_movies
├── data/raw/                     # MovieLens dataset (not included)
├── models/                       # created by training: model.joblib, metrics.json
├── demo.ipynb                    # notebook demo of every function
```

## Setup

pip3 install -r requirements.txt

Download `ml-latest-small.zip` from the [MovieLens page](https://grouplens.org/datasets/movielens/latest/) and unzip it into `data/raw/`, so the files are `data/raw/ml-latest-small/ratings.csv` and `data/raw/ml-latest-small/movies.csv` (see `data/raw/README.md`).

## Train

```python
from movierecommender.train import train

train(
    ratings_path="data/raw/ml-latest-small/ratings.csv",
    movies_path="data/raw/ml-latest-small/movies.csv",
    out_dir="models",
    model_file_name="model.joblib",
    metrics_file_name="metrics.json",
    test_size=0.2,
    cv_folds=5,
    seed=42,
    top_k=10,             # size of the list scored by precision@k and recall@k
    relevant_rating=4.0,  # a test movie counts as relevant if rated at least this
)
```

This writes the trained model bundle to `models/model.joblib` and the cross-validation and test metrics (RMSE, MAE, precision@10, recall@10) to `models/metrics.json`.

## Recommend

```python
from movierecommender import MovieRecommender

rec = MovieRecommender.load("models/model.joblib")

rec.recommend(1, n=5)
# [{'movie_id': 1204, 'title': 'Lawrence of Arabia (1962)', 'genres': ['Adventure', 'Drama', 'War'], 'predicted_rating': 4.81}, ...]   (example shape, not a real result)

rec.recommend_for_ratings({1: 5.0, 2571: 4.5, 296: 2.0}, n=5)

rec.similar_movies(1, n=5)
# [{'movie_id': 3114, 'title': 'Toy Story 2 (1999)', 'genres': [...], 'similarity': 0.31}, ...]   (example shape, not a real result)
```

Each recommendation contains `movie_id`, `title`, `genres` and `predicted_rating`; movies the user already rated are never recommended. Inputs are validated: unknown users or movies, non-integer ids, `n` outside 1 to 100, empty rating dicts and ratings outside 0.5 to 5 raise a `ValueError`.

## How it works

1. **Clean**: drop bad rows and duplicates, then repeatedly drop users and movies with fewer than 5 ratings.
2. **Baseline**: predict `mean + user bias + movie bias`, with the biases shrunk toward 0 when there are few ratings.
3. **Residuals**: what the baseline gets wrong is what the other two models learn.
4. **Select**: 5-fold cross-validation on the training split; the model with the lowest RMSE wins.
5. **Evaluate**: fit on the training split, score once on the test split, both as rating prediction (RMSE, MAE) and as top-10 recommendation (precision, recall).
6. **Ship**: retrain the winner on all data and save it with the movie titles, every user's ratings and a movie-to-movie similarity table.

## Notes

- RMSE measures predicted ratings; precision@10 and recall@10 measure the recommendation lists, which is what users see. A model can be better on one and worse on the other.
- Ranking metrics treat unrated movies as not relevant, so they underestimate real quality: a user may love a movie they simply have not rated.
- Movies with few ratings and brand-new movies cannot be recommended well (the cold-start problem); the 5-rating minimum hides part of it.
- The split is random rather than by time, so the test set can contain ratings made before some training ratings.
- Models are saved with `joblib` (pickle). Only load model files you trust, and load them with the same scikit-learn version used for training.

## Dataset

[MovieLens Latest Small](https://grouplens.org/datasets/movielens/latest/) (GroupLens Research): about 100,000 ratings of 9,700 movies by 610 users. Cite F. M. Harper and J. A. Konstan, *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 2015. GroupLens does not allow redistributing the data, so it is not included.
