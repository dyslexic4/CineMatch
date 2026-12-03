"""
MovieLens 1M recommender pipeline.

  python recsys.py --data archive/            # full run (tuning takes a while)
  python recsys.py --data archive/ --fast     # quick run, one config per model

What it does
  1. Time-based split per user: 70% train / 10% validation / 20% test
  2. Tunes every model on VALIDATION only
  3. Picks blend weights on VALIDATION only
  4. Retrains on train+val and scores TEST exactly once
  5. Retrains on all data and saves artifacts.joblib (for app.py) and model.joblib (full models)
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # recommended by `implicit`

import argparse
import itertools
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from implicit.als import AlternatingLeastSquares
from implicit.bpr import BayesianPersonalizedRanking

THRESH = 4  # rating >= 4 counts as "liked"
K = 10      # evaluation cutoff


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_data(path):
    kw = dict(sep="::", engine="python", encoding="latin-1")
    ratings = pd.read_csv(os.path.join(path, "ratings.dat"),
                          names=["user_id", "movie_id", "rating", "timestamp"], **kw)
    movies = pd.read_csv(os.path.join(path, "movies.dat"),
                         names=["movie_id", "title", "genres"], **kw)
    return ratings, movies


def time_split(ratings, val_frac=0.1, test_frac=0.2):
    """Per user: newest test_frac -> test, the next val_frac -> val, rest -> train."""
    ratings = ratings.sort_values(["user_id", "timestamp"])
    rank = ratings.groupby("user_id").cumcount(ascending=False)
    n = ratings.groupby("user_id")["movie_id"].transform("count")
    n_test = (n * test_frac).round()
    n_val = (n * val_frac).round()
    is_test = rank < n_test
    is_val = (rank >= n_test) & (rank < n_test + n_val)
    return ratings[~is_test & ~is_val], ratings[is_val], ratings[is_test]


class Ctx:
    """Shared user/movie index so every matrix has the same shape."""

    def __init__(self, ratings):
        self.users = pd.Index(np.sort(ratings["user_id"].unique()))
        self.movies = pd.Index(np.sort(ratings["movie_id"].unique()))
        self.nu, self.nm = len(self.users), len(self.movies)

    def rc(self, df):
        return self.users.get_indexer(df["user_id"]), self.movies.get_indexer(df["movie_id"])

    def matrix(self, df, values=None):
        r, c = self.rc(df)
        v = np.ones(len(df)) if values is None else np.asarray(values, dtype=np.float64)
        return csr_matrix((v, (r, c)), shape=(self.nu, self.nm))


# --------------------------------------------------------------------------
# Models: each returns {"scores": (users x movies), "item_emb": (movies x d)}
# --------------------------------------------------------------------------
def zscore(a):
    return (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-9)


def _svd_out(M, k):
    U, s, Vt = svds(M, k=k)
    return dict(scores=((U * s) @ Vt).astype(np.float32),
                user_emb=(U * s).astype(np.float32),
                item_emb=Vt.T.astype(np.float32))


def fit_rating_svd(ctx, train, k):
    mean = train.groupby("user_id")["rating"].transform("mean")
    return _svd_out(ctx.matrix(train, train["rating"] - mean), k)


def fit_binary_svd(ctx, train, k):
    return _svd_out(ctx.matrix(train[train["rating"] >= THRESH]), k)


def fit_als(ctx, train, factors, reg, alpha, iters=15):
    B = ctx.matrix(train[train["rating"] >= THRESH]).astype(np.float32) * alpha
    model = AlternatingLeastSquares(factors=factors, regularization=reg,
                                    iterations=iters, use_gpu=False, random_state=0)
    model.fit(B, show_progress=False)
    U, V = np.asarray(model.user_factors), np.asarray(model.item_factors)
    return dict(scores=(U @ V.T).astype(np.float32),
                user_emb=U.astype(np.float32), item_emb=V.astype(np.float32))


def fit_bpr(ctx, train, factors, lr, iters=100):
    B = ctx.matrix(train[train["rating"] >= THRESH]).astype(np.float32)
    model = BayesianPersonalizedRanking(factors=factors, learning_rate=lr,
                                        regularization=0.01, iterations=iters,
                                        use_gpu=False, random_state=0)
    model.fit(B, show_progress=False)
    U, V = np.asarray(model.user_factors), np.asarray(model.item_factors)
    return dict(scores=(U @ V.T).astype(np.float32),
                user_emb=U.astype(np.float32), item_emb=V.astype(np.float32))


def fit_popularity(ctx, train):
    stats = train.groupby("movie_id")["rating"].agg(["mean", "count"])
    C, m = stats["mean"].mean(), stats["count"].quantile(0.80)
    score = (stats["count"] / (stats["count"] + m)) * stats["mean"] \
        + (m / (stats["count"] + m)) * C
    s = score.reindex(ctx.movies).fillna(score.min()).values.astype(np.float32)
    return dict(scores=np.tile(s, (ctx.nu, 1)), user_emb=None, item_emb=None)


# --------------------------------------------------------------------------
# Evaluation (vectorised)
# --------------------------------------------------------------------------
def top_n(S, n):
    top = np.argpartition(-S, n, axis=1)[:, :n]
    order = np.argsort(-np.take_along_axis(S, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1)


def evaluate(ctx, scores, seen_df, target_df, k=K):
    """Hide `seen_df` items, rank the rest, compare with liked items in `target_df`."""
    S = scores.copy()
    r, c = ctx.rc(seen_df)
    S[r, c] = -np.inf
    top = top_n(S, k)

    rel = np.zeros((ctx.nu, ctx.nm), dtype=bool)
    tr, tc = ctx.rc(target_df[target_df["rating"] >= THRESH])
    rel[tr, tc] = True
    n_rel = rel.sum(1)
    ok = n_rel > 0

    hits = np.take_along_axis(rel, top, axis=1)
    h = hits.sum(1)
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (hits * disc).sum(1)
    idcg = np.cumsum(disc)[np.clip(np.minimum(n_rel, k), 1, None) - 1]
    return dict(P=(h / k)[ok].mean(),
                R=(h / np.maximum(n_rel, 1))[ok].mean(),
                NDCG=(dcg / idcg)[ok].mean(),
                Cov=len(np.unique(top)) / ctx.nm)


# --------------------------------------------------------------------------
# Tuning + blending (validation only)
# --------------------------------------------------------------------------
def get_grids(fast):
    if fast:
        return {
            "rating_svd": (fit_rating_svd, {"k": [20]}),
            "binary_svd": (fit_binary_svd, {"k": [20]}),
            "als": (fit_als, {"factors": [32], "reg": [0.1], "alpha": [15]}),
            "bpr": (fit_bpr, {"factors": [32], "lr": [0.05]}),
        }
    return {
        "rating_svd": (fit_rating_svd, {"k": [10, 20, 30]}),
        "binary_svd": (fit_binary_svd, {"k": [10, 20, 30, 50]}),
        "als": (fit_als, {"factors": [32, 64], "reg": [0.01, 0.1], "alpha": [15, 40]}),
        "bpr": (fit_bpr, {"factors": [32, 64], "lr": [0.01, 0.05]}),
    }


def tune(ctx, name, fit_fn, grid, train, val):
    print(f"\nTuning {name} on validation")
    best = None
    keys = list(grid)
    for combo in itertools.product(*grid.values()):
        params = dict(zip(keys, combo))
        t = time.time()
        out = fit_fn(ctx, train, **params)
        m = evaluate(ctx, out["scores"], train, val)
        print(f"  {params}  P={m['P']:.4f} R={m['R']:.4f} NDCG={m['NDCG']:.4f}  ({time.time() - t:.0f}s)")
        if best is None or m["NDCG"] > best["m"]["NDCG"]:
            best = dict(params=params, m=m, z=zscore(out["scores"]))
    print(f"  -> best {name}: {best['params']}")
    return best


def weight_grid(n, step=0.25):
    steps = int(round(1 / step))
    for combo in itertools.product(range(steps + 1), repeat=n):
        if sum(combo) == steps:
            yield tuple(c / steps for c in combo)


def blend(zs, weights):
    out = np.zeros_like(next(iter(zs.values())))
    for name, w in weights.items():
        if w:
            out += w * zs[name]
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main(path, out_path, fast):
    ratings, movies = load_data(path)
    ctx = Ctx(ratings)
    train, val, test = time_split(ratings)
    trainval = pd.concat([train, val])
    print(f"train={len(train):,}  val={len(val):,}  test={len(test):,}")

    grids = get_grids(fast)
    names = list(grids)

    # 1) tune each model on validation
    best = {n: tune(ctx, n, fn, g, train, val) for n, (fn, g) in grids.items()}
    params = {n: best[n]["params"] for n in names}

    # 2) choose blend weights on validation
    zs = {n: best[n]["z"] for n in names}
    best_w, best_ndcg = None, -1.0
    for w in weight_grid(len(names)):
        weights = dict(zip(names, w))
        m = evaluate(ctx, blend(zs, weights), train, val)
        if m["NDCG"] > best_ndcg:
            best_w, best_ndcg = weights, m["NDCG"]
    print(f"\nBlend weights (validation NDCG {best_ndcg:.4f}): {best_w}")
    del zs, best

    # 3) retrain on train+val, evaluate on the test set ONCE
    print("\nRetraining on train+val and scoring the test set...")
    fitted = {n: grids[n][0](ctx, trainval, **params[n]) for n in names}
    results = {"Popularity": evaluate(ctx, fit_popularity(ctx, trainval)["scores"], trainval, test)}
    for n in names:
        results[n] = evaluate(ctx, fitted[n]["scores"], trainval, test)
    test_blend = blend({n: zscore(fitted[n]["scores"]) for n in names}, best_w)
    results["BLEND"] = evaluate(ctx, test_blend, trainval, test)
    table = pd.DataFrame(results).T.round(4)
    print("\n=== TEST RESULTS (k=10) ===")
    print(table.to_string())
    table.to_csv("results.csv")
    del fitted, test_blend

    # 4) retrain on everything and build the demo artifacts
    print("\nTraining final models on all data for the demo...")
    final = {n: grids[n][0](ctx, ratings, **params[n]) for n in names}
    S = blend({n: zscore(final[n]["scores"]) for n in names}, best_w)
    r, c = ctx.rc(ratings)
    S[r, c] = -np.inf
    top = top_n(S, 50)

    emb_src = "als" if "als" in final else names[0]
    emb = final[emb_src]["item_emb"]
    emb = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9)

    liked = (ratings[ratings["rating"] >= THRESH]
             .sort_values(["user_id", "timestamp"]).groupby("user_id").tail(10))
    history = {int(u): [(int(m), int(x)) for m, x in zip(g["movie_id"], g["rating"])]
               for u, g in liked.groupby("user_id")}

    counts = ratings["movie_id"].value_counts()
    mi = movies.set_index("movie_id")
    popular_ids = [int(m) for m in counts.index if m in mi.index]
    artifacts = dict(
        user_ids=ctx.users.values.astype(int),
        top_recs=ctx.movies.values[top].astype(int),
        titles={int(m): t for m, t in mi["title"].items()},
        genres={int(m): g for m, g in mi["genres"].items()},
        liked_history=history,
        seen=ctx.matrix(ratings).astype(np.float32),
        movie_ids=ctx.movies.values.astype(int),
        item_emb=emb,
        movie_index={int(m): i for i, m in enumerate(ctx.movies.values)},
        popular_titles=[mi.loc[m, "title"] for m in popular_ids],
        title_to_id={mi.loc[m, "title"]: m for m in popular_ids},
    )
    joblib.dump(artifacts, out_path, compress=3)

    bundle = dict(
        user_ids=ctx.users.values.astype(int),
        movie_ids=ctx.movies.values.astype(int),
        blend_weights=best_w,
        params=params,
        models={n: dict(user_emb=final[n]["user_emb"], item_emb=final[n]["item_emb"])
                for n in names},
    )
    model_path = os.path.join(os.path.dirname(out_path) or ".", "model.joblib")
    joblib.dump(bundle, model_path, compress=3)
    print(f"Saved {out_path} and {model_path}. Now run:  streamlit run app.py")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="archive/", help="folder with ratings.dat, movies.dat")
    ap.add_argument("--out", default="artifacts.joblib")
    ap.add_argument("--fast", action="store_true", help="one config per model, quick run")
    args = ap.parse_args()
    main(args.data, args.out, args.fast)
