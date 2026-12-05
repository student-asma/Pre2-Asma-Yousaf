"""
Clustering Quality Evaluation Module (Clustering/eval_cluster.py)
Implements Section 3 (Step 6), Section 4.5, and Section 6.4 evaluation requirements:
- Silhouette Score (Cosine & Euclidean)
- Davies-Bouldin Index (DBI)
- Calinski-Harabasz Index (CHI)
- Intra-cluster cohesion (average cosine similarity to cluster centroid)
- Inter-cluster separation (pairwise cosine distance between cluster centroids)
- Cluster size distribution & balance metrics
"""

from typing import Any, Dict, Optional

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.metrics.pairwise import cosine_distances, cosine_similarity


def evaluate_clustering_result(
    X: np.ndarray,
    labels: np.ndarray,
    centroids: Optional[np.ndarray] = None,
    sample_size: int = 12000,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Compute comprehensive internal clustering quality metrics on assigned cluster labels.
    Excludes noise points (label == -1) when computing cluster validity indices,
    and reports noise ratio separately.
    """
    total_points = len(labels)
    valid_mask = (labels >= 0)
    noise_count = int(np.sum(~valid_mask))
    noise_pct = round(100.0 * noise_count / max(total_points, 1), 2)

    X_valid = X[valid_mask]
    y_valid = labels[valid_mask]
    unique_labels, counts = np.unique(y_valid, return_counts=True)
    n_clusters = len(unique_labels)

    if n_clusters < 2 or len(X_valid) < n_clusters + 1:
        return {
            "n_clusters_discovered": int(n_clusters),
            "noise_points_count": noise_count,
            "noise_percentage": noise_pct,
            "status": "insufficient_clusters_for_internal_metrics",
        }

    # Subsample for O(N^2) Silhouette computation efficiency while keeping full N for DBI & CHI
    rng = np.random.RandomState(random_state)
    if len(X_valid) > sample_size:
        idx = rng.choice(len(X_valid), size=sample_size, replace=False)
        X_sub = X_valid[idx]
        y_sub = y_valid[idx]
    else:
        X_sub = X_valid
        y_sub = y_valid

    sil_cosine = float(silhouette_score(X_sub, y_sub, metric="cosine"))
    sil_euclid = float(silhouette_score(X_sub, y_sub, metric="euclidean"))
    db_index = float(davies_bouldin_score(X_valid, y_valid))
    ch_index = float(calinski_harabasz_score(X_valid, y_valid))

    # Compute cluster centroids if not provided
    if centroids is None or len(centroids) != n_clusters:
        centroids = np.vstack([X_valid[y_valid == cid].mean(axis=0) for cid in unique_labels])

    # Normalize centroids for cosine calculations
    norms = np.linalg.norm(centroids, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    norm_centroids = centroids / norms

    # Intra-cluster cosine similarity (cohesion)
    intra_sims = []
    for idx_c, cid in enumerate(unique_labels):
        c_points = X_valid[y_valid == cid]
        sims = np.dot(c_points, norm_centroids[idx_c])
        intra_sims.append(float(np.mean(sims)))
    mean_intra_sim = float(np.mean(intra_sims))

    # Inter-cluster centroid cosine distance (separation)
    pairwise_dist = cosine_distances(norm_centroids)
    upper_tri = pairwise_dist[np.triu_indices(n_clusters, k=1)]
    mean_inter_dist = float(np.mean(upper_tri)) if len(upper_tri) > 0 else 0.0
    min_inter_dist = float(np.min(upper_tri)) if len(upper_tri) > 0 else 0.0
    max_inter_dist = float(np.max(upper_tri)) if len(upper_tri) > 0 else 0.0

    size_dist = {f"cluster_{int(k)}": int(v) for k, v in zip(unique_labels, counts)}
    max_min_ratio = round(float(np.max(counts)) / max(float(np.min(counts)), 1.0), 2)

    return {
        "n_clusters_discovered": int(n_clusters),
        "assigned_points_count": int(len(X_valid)),
        "noise_points_count": noise_count,
        "noise_percentage": noise_pct,
        "silhouette_score_cosine": round(sil_cosine, 4),
        "silhouette_score_euclidean": round(sil_euclid, 4),
        "davies_bouldin_index": round(db_index, 4),
        "calinski_harabasz_index": round(ch_index, 2),
        "mean_intra_cluster_cosine_similarity": round(mean_intra_sim, 4),
        "mean_inter_cluster_centroid_cosine_distance": round(mean_inter_dist, 4),
        "min_inter_cluster_centroid_cosine_distance": round(min_inter_dist, 4),
        "max_inter_cluster_centroid_cosine_distance": round(max_inter_dist, 4),
        "cluster_size_distribution": size_dist,
        "max_to_min_cluster_size_ratio": max_min_ratio,
    }
