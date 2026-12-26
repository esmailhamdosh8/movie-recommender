from __future__ import annotations

import numpy as np
from scipy import sparse

MIN_RATING = 0.5
MAX_RATING = 5.0


def group_indices(index, n) -> list[np.ndarray]:
    order = np.argsort(index, kind="stable")
    return np.split(order, np.cumsum(np.bincount(index, minlength=n))[:-1])


def fit_biases(user_idx, item_idx, ratings, n_users, n_items, reg_user, reg_item, n_iter):
    mu = float(ratings.mean())
    user_bias, item_bias = np.zeros(n_users), np.zeros(n_items)
    user_counts = np.bincount(user_idx, minlength=n_users)
    item_counts = np.bincount(item_idx, minlength=n_items)
    for _ in range(n_iter):
        item_bias = np.bincount(item_idx, weights=ratings - mu - user_bias[user_idx], minlength=n_items) / (reg_item + item_counts)
        user_bias = np.bincount(user_idx, weights=ratings - mu - item_bias[item_idx], minlength=n_users) / (reg_user + user_counts)
    return mu, user_bias, item_bias


def item_similarity(user_idx, item_idx, residuals, n_users, n_items, k=30, shrinkage=10.0) -> sparse.csr_matrix:
    values = sparse.csr_matrix((residuals.astype(np.float32), (user_idx, item_idx)), shape=(n_users, n_items))
    rated = sparse.csr_matrix((np.ones(len(user_idx), dtype=np.float32), (user_idx, item_idx)), shape=(n_users, n_items))
    sim = (values.T @ values).toarray()
    norms = np.sqrt(np.diag(sim)).astype(np.float32)
    sim /= np.outer(norms, norms) + 1e-9
    counts = (rated.T @ rated).toarray()
    sim *= counts / (counts + shrinkage)
    del counts
    np.fill_diagonal(sim, 0.0)

    k = min(k, n_items - 1)
    if k <= 0:
        return sparse.csr_matrix((n_items, n_items), dtype=np.float32)
    top = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    rows = np.repeat(np.arange(n_items), k)
    cols = top.ravel()
    vals = sim[rows, cols]
    keep = vals > 0
    return sparse.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n_items, n_items))


class BaselineModel:
    def __init__(self, reg_user=15.0, reg_item=10.0, n_iter=10):
        self.reg_user = reg_user
        self.reg_item = reg_item
        self.n_iter = n_iter

    def _fit_baseline(self, user_idx, item_idx, ratings, n_users, n_items):
        self.mu_, user_bias, self.item_bias_ = fit_biases(
            user_idx, item_idx, ratings, n_users, n_items, self.reg_user, self.reg_item, self.n_iter
        )
        return ratings - self.mu_ - user_bias[user_idx] - self.item_bias_[item_idx]

    def fit(self, user_idx, item_idx, ratings, n_users, n_items):
        self._fit_baseline(user_idx, item_idx, ratings, n_users, n_items)
        return self

    def baseline(self, item_idx, ratings) -> np.ndarray:
        user_bias = 0.0
        if len(ratings):
            user_bias = float(np.sum(ratings - self.mu_ - self.item_bias_[item_idx]) / (self.reg_user + len(ratings)))
        return self.mu_ + user_bias + self.item_bias_

    def score_user(self, item_idx, ratings) -> np.ndarray:
        return self.baseline(item_idx, ratings)


class ItemKNNModel(BaselineModel):
    def __init__(self, k=30, shrinkage=10.0, damping=1.0, reg_user=15.0, reg_item=10.0, n_iter=10):
        super().__init__(reg_user, reg_item, n_iter)
        self.k = k
        self.shrinkage = shrinkage
        self.damping = damping

    def fit(self, user_idx, item_idx, ratings, n_users, n_items):
        residuals = self._fit_baseline(user_idx, item_idx, ratings, n_users, n_items)
        self.similarity_ = item_similarity(user_idx, item_idx, residuals, n_users, n_items, self.k, self.shrinkage)
        return self

    def score_user(self, item_idx, ratings) -> np.ndarray:
        base = self.baseline(item_idx, ratings)
        if len(ratings) == 0:
            return base
        weights = self.similarity_[:, item_idx]
        residuals = ratings - base[item_idx]
        numerator = np.asarray(weights @ residuals).ravel()
        denominator = np.asarray(abs(weights).sum(axis=1)).ravel()
        return base + numerator / (denominator + self.damping)


class MatrixFactorizationModel(BaselineModel):
    def __init__(self, n_factors=20, reg=0.1, n_als_iter=10, random_state=42, reg_user=15.0, reg_item=10.0, n_iter=10):
        super().__init__(reg_user, reg_item, n_iter)
        self.n_factors = n_factors
        self.reg = reg
        self.n_als_iter = n_als_iter
        self.random_state = random_state

    def _solve(self, factors, residuals):
        gram = factors.T @ factors + self.reg * (len(residuals) + self.n_factors) * np.eye(self.n_factors)
        return np.linalg.solve(gram, factors.T @ residuals)

    def fit(self, user_idx, item_idx, ratings, n_users, n_items):
        residuals = self._fit_baseline(user_idx, item_idx, ratings, n_users, n_items)
        rng = np.random.default_rng(self.random_state)
        user_factors = np.zeros((n_users, self.n_factors))
        item_factors = rng.normal(0, 0.1, (n_items, self.n_factors))
        by_user = group_indices(user_idx, n_users)
        by_item = group_indices(item_idx, n_items)
        for _ in range(self.n_als_iter):
            for u, rows in enumerate(by_user):
                if len(rows):
                    user_factors[u] = self._solve(item_factors[item_idx[rows]], residuals[rows])
            for i, rows in enumerate(by_item):
                if len(rows):
                    item_factors[i] = self._solve(user_factors[user_idx[rows]], residuals[rows])
                else:
                    item_factors[i] = 0.0
        self.item_factors_ = item_factors
        return self

    def score_user(self, item_idx, ratings) -> np.ndarray:
        base = self.baseline(item_idx, ratings)
        if len(ratings) == 0:
            return base
        user_vector = self._solve(self.item_factors_[item_idx], ratings - base[item_idx])
        return base + self.item_factors_ @ user_vector


def build_candidates(random_state=42) -> dict:
    return {
        "baseline": BaselineModel(reg_user=15.0, reg_item=10.0),
        "item_knn": ItemKNNModel(k=30, shrinkage=10.0),
        "matrix_factorization": MatrixFactorizationModel(n_factors=20, reg=0.1, random_state=random_state),
    }
