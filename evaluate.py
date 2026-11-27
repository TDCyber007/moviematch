import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_data
from models import Engine

K = 10


def metrics(top_mids, relevant, k=K):
    hits = np.array([m in relevant for m in top_mids[:k]], dtype=float)
    precision = hits.sum() / k
    recall = hits.sum() / len(relevant)
    dcg = (hits / np.log2(np.arange(2, k + 2))).sum()
    idcg = (1 / np.log2(np.arange(2, min(len(relevant), k) + 2))).sum()
    return precision, recall, dcg / idcg


def main():
    movies, ratings = load_data()
    rng = np.random.default_rng(42)
    test_mask = rng.random(len(ratings)) < 0.2
    train, test = ratings[~test_mask], ratings[test_mask]

    eng = Engine(movies, train, all_users=ratings["userId"].unique()).fit()

    relevant = (
        test[test["rating"] >= 4].groupby("userId")["movieId"].apply(set).to_dict()
    )
    users = [u for u, s in relevant.items() if len(s) >= 3]
    movie_ids = eng.movies["movieId"].to_numpy()

    results = {m: [] for m in Engine.METHODS}
    for uid in users:
        u = eng.uid_to_idx[uid]
        for method in Engine.METHODS:
            top = eng.recommend_idx(u, method, K)
            results[method].append(metrics(movie_ids[top], relevant[uid]))

    rows = []
    for method, vals in results.items():
        p, r, n = np.mean(vals, axis=0)
        rows.append({"model": method, f"precision@{K}": p,
                     f"recall@{K}": r, f"ndcg@{K}": n})
    table = pd.DataFrame(rows).round(4)
    print(table.to_string(index=False))
    table.to_csv("results.csv", index=False)

    ax = table.set_index("model").plot(kind="bar", figsize=(8, 4.5), rot=0)
    ax.set_title(f"Model comparison on {len(users)} users (held-out ratings)")
    plt.tight_layout()
    plt.savefig("screenshots/model_comparison.png", dpi=150)


if __name__ == "__main__":
    main()