"""
evaluation.py - helpers to evaluate clustering results WITHOUT labels.

Clustering has no ground truth, so Accuracy / Precision / Recall / F1 / ROC-AUC do not exist here.
We use three *internal* indices plus a stability check:

    Silhouette Score        (-1 .. 1)  higher is better : separation vs cohesion of each point
    Davies-Bouldin Index    (0 .. inf) LOWER is better  : average similarity between a cluster and its closest rival
    Calinski-Harabasz Score (0 .. inf) higher is better : between-cluster / within-cluster dispersion
    Stability (ARI)         (0 .. 1)   higher is better : do we get the same clusters on a different 80 % sample?
"""
import numpy as np
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)


def evaluate_clustering(X, labels):
    """
    Internal validation metrics for one clustering.
    DBSCAN noise points (label -1) are excluded from the three scores and reported as `noise_pct`.
    Cluster sizes are given as % of ALL rows so that tiny / giant clusters are easy to spot.
    """
    labels = np.asarray(labels)
    mask = labels != -1
    ids, counts = np.unique(labels[mask], return_counts=True)
    result = {
        "n_clusters": int(len(ids)),
        "noise_pct": float(100 * (~mask).mean()),
        "smallest_cluster_pct": float(100 * counts.min() / len(labels)) if len(ids) else np.nan,
        "largest_cluster_pct": float(100 * counts.max() / len(labels)) if len(ids) else np.nan,
        "silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan,
    }
    if len(ids) >= 2:
        result["silhouette"] = float(silhouette_score(X[mask], labels[mask]))
        result["davies_bouldin"] = float(davies_bouldin_score(X[mask], labels[mask]))
        result["calinski_harabasz"] = float(calinski_harabasz_score(X[mask], labels[mask]))
    return result


def silhouette_scorer(estimator, X, y=None):
    """
    Custom *unsupervised* scorer for GridSearchCV (higher = better).
    GridSearchCV fits the estimator on the training folds, then calls this function on the held-out fold:
    the held-out properties are assigned with `predict` and their silhouette is measured.
    Works for estimators that have `predict` (KMeans, GaussianMixture, MiniBatchKMeans).
    """
    labels = estimator.predict(X)
    if len(np.unique(labels)) < 2:
        return -1.0                      # a single cluster cannot be scored: worst possible value
    return float(silhouette_score(X, labels))


def stability_ari(make_model, X, n_runs=10, frac=0.8, seed=42):
    """
    Cluster stability. Re-cluster `n_runs` random samples that contain `frac` of the rows and compare each result
    with the full-data clustering on the SAME rows using the Adjusted Rand Index
    (1 = identical partition, ~0 = unrelated). `make_model` is a function that returns a fresh unfitted model.
    """
    rng = np.random.RandomState(seed)
    full = make_model().fit_predict(X)
    scores = []
    for _ in range(n_runs):
        idx = rng.choice(len(X), size=int(frac * len(X)), replace=False)
        sub = make_model().fit_predict(X[idx])
        scores.append(adjusted_rand_score(full[idx], sub))
    return float(np.mean(scores))


def eta_squared(values, labels):
    """
    Share of a variable's variance that is 'explained' by the clusters (0..1) = between-cluster SS / total SS.
    A high value means the variable strongly differs from cluster to cluster.
    """
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    ok = ~np.isnan(values)
    values, labels = values[ok], labels[ok]
    grand = values.mean()
    ss_total = ((values - grand) ** 2).sum()
    ss_between = sum((labels == k).sum() * (values[labels == k].mean() - grand) ** 2 for k in np.unique(labels))
    return float(ss_between / ss_total)
