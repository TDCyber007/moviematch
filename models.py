import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def minmax(x):
    x = np.asarray(x, dtype=np.float64)
    return (x - x.min()) / (x.max() - x.min() + 1e-9)


def center_rows(R):
    R = R.tocsr().astype(np.float32)
    sums = np.asarray(R.sum(axis=1)).ravel()
    counts = np.diff(R.indptr)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    Rc = R.copy()
    Rc.data = Rc.data - np.repeat(means, counts)
    return Rc, means


class Engine:
    METHODS = ("popular", "content", "collab", "svd", "hybrid")

    def __init__(self, movies, ratings, all_users=None, min_ratings=5):
        self.movies = movies.reset_index(drop=True)
        self.mid_to_idx = {m: i for i, m in enumerate(self.movies["movieId"])}
        self.title_to_idx = {t: i for i, t in enumerate(self.movies["title"])}
        users = np.sort(all_users if all_users is not None else ratings["userId"].unique())
        self.users = users
        self.uid_to_idx = {u: i for i, u in enumerate(users)}
        self.min_ratings = min_ratings

        r = ratings[ratings["movieId"].isin(self.mid_to_idx)]
        rows = r["userId"].map(self.uid_to_idx).to_numpy()
        cols = r["movieId"].map(self.mid_to_idx).to_numpy()
        self.R = csr_matrix(
            (r["rating"].to_numpy(dtype=np.float32), (rows, cols)),
            shape=(len(users), len(self.movies)),
        )

    def fit(self, n_factors=50, k_neighbors=30, weights=(0.35, 0.35, 0.20, 0.10)):
        R = self.R
        self.weights = weights

        self.item_counts = np.asarray((R > 0).sum(axis=0)).ravel()
        sums = np.asarray(R.sum(axis=0)).ravel()
        mean_i = np.divide(sums, self.item_counts, out=np.zeros_like(sums),
                           where=self.item_counts > 0)
        C, m = R.sum() / R.nnz, 20
        v = self.item_counts
        self.pop = (v / (v + m)) * mean_i + (m / (v + m)) * C

        self.vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        self.tfidf = self.vectorizer.fit_transform(self.movies["content"])

        self.Rc, self.user_means = center_rows(R)
        self.B = (R > 0).astype(np.float32).tocsr()

        sim = cosine_similarity(self.Rc)
        np.fill_diagonal(sim, 0)
        sim = np.clip(sim, 0, None)
        k = min(k_neighbors, sim.shape[1] - 1)
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        mask = np.zeros_like(sim, dtype=bool)
        np.put_along_axis(mask, idx, True, axis=1)
        self.sim = np.where(mask, sim, 0)

        self.svd = TruncatedSVD(n_components=n_factors, random_state=42)
        self.U = self.svd.fit_transform(self.Rc)
        return self

    def _score_content(self, u):
        profile = self.Rc[u] @ self.tfidf
        if profile.nnz == 0:
            return np.zeros(len(self.movies))
        return cosine_similarity(profile, self.tfidf).ravel()

    def _score_collab(self, u):
        s = self.sim[u]
        num = self.Rc.T @ s
        den = self.B.T @ s
        return num / (den + 1.0)

    def _score_svd(self, u):
        return self.U[u] @ self.svd.components_ + self.user_means[u]

    def scores(self, u, method):
        if method == "popular":
            return self.pop.copy()
        if method == "content":
            return self._score_content(u)
        if method == "collab":
            return self._score_collab(u)
        if method == "svd":
            return self._score_svd(u)
        w = self.weights
        return (
            w[0] * minmax(self._score_collab(u))
            + w[1] * minmax(self._score_svd(u))
            + w[2] * minmax(self._score_content(u))
            + w[3] * minmax(self.pop)
        )

    def _top(self, scores, exclude, n):
        s = np.asarray(scores, dtype=np.float64).copy()
        s[self.item_counts < self.min_ratings] = -np.inf
        s[list(exclude)] = -np.inf
        return np.argsort(-s)[:n]

    def recommend_idx(self, u, method="hybrid", n=10):
        seen = self.R[u].indices
        return self._top(self.scores(u, method), seen, n)

    def _frame(self, top, scores):
        df = self.movies.iloc[top][["title", "genres"]].copy()
        df["score"] = np.round(np.asarray(scores)[top], 3)
        df["num_ratings"] = self.item_counts[top]
        return df.reset_index(drop=True)

    def recommend(self, user_id, method="hybrid", n=10):
        u = self.uid_to_idx[user_id]
        scores = self.scores(u, method)
        top = self._top(scores, self.R[u].indices, n)
        return self._frame(top, scores)

    def similar(self, title, n=10):
        i = self.title_to_idx[title]
        sim = cosine_similarity(self.tfidf[i], self.tfidf).ravel()
        scores = 0.85 * minmax(sim) + 0.15 * minmax(self.pop)
        return self._frame(self._top(scores, [i], n), scores)

    def from_titles(self, titles, n=10):
        idxs = [self.title_to_idx[t] for t in titles]
        profile = np.asarray(self.tfidf[idxs].mean(axis=0))
        sim = cosine_similarity(profile, self.tfidf).ravel()
        scores = 0.85 * minmax(sim) + 0.15 * minmax(self.pop)
        return self._frame(self._top(scores, idxs, n), scores)