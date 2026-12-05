"""
Unsupervised Clustering Implementation Module (Clustering/cluster.py)
Implements Section 3 (Step 6), Section 4.5, and Section 6.4:
1. Explores Centroid-Based Clustering (K-Means across k=5,6,7,8,9 & MiniBatchKMeans).
2. Explores Density-Based Clustering (DBSCAN across eps & min_samples parameter grid).
3. Compares approaches using internal metrics (Silhouette, Davies-Bouldin, Calinski-Harabasz,
   Intra-cluster cohesion, Inter-cluster separation, and cluster balance).
4. Assigns cluster identifiers (cluster_id 0..6) and confidence scores to every article,
   and handles low-confidence boundary / noise observations.
"""

import logging
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.cluster import DBSCAN, KMeans, MiniBatchKMeans

from Clustering.eval_cluster import evaluate_clustering_result


class NewsClusteringEngine:
    """Runs unsupervised clustering experiments and produces final cluster assignments."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.c_cfg = config.get("clustering_settings", {})
        self.seed = int(config.get("random_seed", 42))
        self.eval_sample_size = int(self.c_cfg.get("eval_sample_size", 12000))
        self.logger = logging.getLogger("clustering_pipeline")

    def run_kmeans_parameter_sweep(
        self,
        X: np.ndarray,
    ) -> Tuple[List[Dict[str, Any]], KMeans]:
        """
        Investigate the effect of different cluster counts k in Centroid-Based K-Means.
        Returns: (sweep_results_list, selected_best_kmeans_model)
        """
        km_cfg = self.c_cfg.get("kmeans_parameter_sweep", {})
        k_values = km_cfg.get("k_values", [5, 6, 7, 8, 9])
        n_init = int(km_cfg.get("n_init", 15))
        max_iter = int(km_cfg.get("max_iter", 300))
        target_k = int(self.c_cfg.get("target_n_clusters", 7))

        sweep_results: List[Dict[str, Any]] = []
        selected_model: KMeans = None  # type: ignore

        for k in k_values:
            t0 = time.time()
            self.logger.info(f"[Experiment: K-Means Sweep] Fitting KMeans(n_clusters={k}, n_init={n_init}, random_state={self.seed})...")
            km = KMeans(
                n_clusters=int(k),
                n_init=n_init,
                max_iter=max_iter,
                random_state=self.seed,
            )
            labels = km.fit_predict(X)
            elapsed = round(time.time() - t0, 2)

            metrics = evaluate_clustering_result(
                X,
                labels,
                centroids=km.cluster_centers_,
                sample_size=self.eval_sample_size,
                random_state=self.seed,
            )
            metrics["algorithm"] = "KMeans (Centroid-Based)"
            metrics["k_parameter"] = int(k)
            metrics["inertia_sse"] = round(float(km.inertia_), 2)
            metrics["fit_time_seconds"] = elapsed
            sweep_results.append(metrics)

            self.logger.info(
                f"  -> K={k} | Cosine Silhouette: {metrics['silhouette_score_cosine']} | "
                f"Davies-Bouldin: {metrics['davies_bouldin_index']} | "
                f"Calinski-Harabasz: {metrics['calinski_harabasz_index']}"
            )

            if int(k) == target_k:
                selected_model = km

        if selected_model is None:
            selected_model = KMeans(n_clusters=target_k, n_init=n_init, max_iter=max_iter, random_state=self.seed).fit(X)

        return sweep_results, selected_model

    def run_minibatch_kmeans_comparison(self, X: np.ndarray) -> Dict[str, Any]:
        """Evaluate MiniBatchKMeans as an alternative centroid-based clustering algorithm."""
        mb_cfg = self.c_cfg.get("minibatch_kmeans", {})
        k = int(mb_cfg.get("n_clusters", 7))
        batch_size = int(mb_cfg.get("batch_size", 2048))
        n_init = int(mb_cfg.get("n_init", 10))

        t0 = time.time()
        self.logger.info(f"[Experiment: MiniBatchKMeans] Fitting MiniBatchKMeans(n_clusters={k}, batch_size={batch_size})...")
        mbk = MiniBatchKMeans(
            n_clusters=k,
            batch_size=batch_size,
            n_init=n_init,
            random_state=self.seed,
        )
        labels = mbk.fit_predict(X)
        elapsed = round(time.time() - t0, 2)

        metrics = evaluate_clustering_result(
            X,
            labels,
            centroids=mbk.cluster_centers_,
            sample_size=self.eval_sample_size,
            random_state=self.seed,
        )
        metrics["algorithm"] = "MiniBatchKMeans (Centroid-Based)"
        metrics["batch_size"] = batch_size
        metrics["inertia_sse"] = round(float(mbk.inertia_), 2)
        metrics["fit_time_seconds"] = elapsed
        return metrics

    def run_dbscan_parameter_sweep(self, X: np.ndarray) -> List[Dict[str, Any]]:
        """
        Explore Density-Based Clustering (DBSCAN) across different eps and min_samples parameters.
        Evaluates density cluster formation, noise percentage, and core cluster metrics.
        """
        db_cfg = self.c_cfg.get("dbscan_parameter_sweep", {})
        sample_size = min(int(db_cfg.get("sample_size", 15000)), len(X))
        eps_values = db_cfg.get("eps_values", [0.42, 0.48, 0.54])
        min_samples_values = db_cfg.get("min_samples_values", [10, 15, 25])
        metric = db_cfg.get("metric", "euclidean")

        rng = np.random.RandomState(self.seed)
        sub_idx = rng.choice(len(X), size=sample_size, replace=False)
        X_sub = X[sub_idx]

        dbscan_results: List[Dict[str, Any]] = []
        for eps in eps_values:
            for ms in min_samples_values:
                t0 = time.time()
                self.logger.info(f"[Experiment: DBSCAN Sweep] Fitting DBSCAN(eps={eps}, min_samples={ms}) on {sample_size:,} sample...")
                db = DBSCAN(eps=float(eps), min_samples=int(ms), metric=metric, n_jobs=-1)
                labels = db.fit_predict(X_sub)
                elapsed = round(time.time() - t0, 2)

                eval_res = evaluate_clustering_result(
                    X_sub,
                    labels,
                    centroids=None,
                    sample_size=min(8000, sample_size),
                    random_state=self.seed,
                )
                eval_res["algorithm"] = "DBSCAN (Density-Based)"
                eval_res["eps"] = float(eps)
                eval_res["min_samples"] = int(ms)
                eval_res["evaluated_sample_size"] = sample_size
                eval_res["fit_time_seconds"] = elapsed
                dbscan_results.append(eval_res)

                self.logger.info(
                    f"  -> DBSCAN(eps={eps}, min_samples={ms}) | Clusters: {eval_res['n_clusters_discovered']} | "
                    f"Noise: {eval_res['noise_percentage']}% | Silhouette (core): {eval_res.get('silhouette_score_cosine', 'N/A')}"
                )

        return dbscan_results

    def assign_clusters_with_confidence(
        self,
        X: np.ndarray,
        kmeans_model: KMeans,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        Assign cluster_id (0..6) to every article and compute cosine similarity confidence
        to its assigned cluster centroid. Handles uncertain/boundary articles explicitly.
        Returns: (cluster_ids, confidences, second_best_margins, normalized_centroids, uncertainty_summary)
        """
        cluster_ids = kmeans_model.predict(X).astype(int)
        centroids = kmeans_model.cluster_centers_.astype(np.float32)

        # Normalize centroids to unit length so dot product with L2-normalized X equals Cosine Similarity
        c_norms = np.linalg.norm(centroids, axis=1, keepdims=True)
        c_norms[c_norms == 0] = 1.0
        norm_centroids = centroids / c_norms

        # Cosine similarity matrix: shape (N, K)
        sim_matrix = np.dot(X, norm_centroids.T)
        assigned_confidences = sim_matrix[np.arange(len(X)), cluster_ids]

        # Compute margin between 1st best and 2nd best cluster similarity
        sorted_sims = np.sort(sim_matrix, axis=1)
        margins = sorted_sims[:, -1] - sorted_sims[:, -2]

        unc_cfg = self.c_cfg.get("uncertainty_and_outlier_handling", {})
        core_thresh = float(unc_cfg.get("core_confidence_threshold", 0.30))

        is_core = (assigned_confidences >= core_thresh)
        core_count = int(np.sum(is_core))
        boundary_count = int(len(X) - core_count)

        uncertainty_summary = {
            "confidence_measure": "Cosine Similarity between L2-normalized 384-dim all-MiniLM-L6-v2 article embedding and assigned cluster centroid",
            "core_confidence_threshold": core_thresh,
            "high_confidence_core_articles_count": core_count,
            "high_confidence_core_percentage": round(100.0 * core_count / max(len(X), 1), 2),
            "low_confidence_boundary_articles_count": boundary_count,
            "low_confidence_boundary_percentage": round(100.0 * boundary_count / max(len(X), 1), 2),
            "mean_assignment_confidence": round(float(np.mean(assigned_confidences)), 4),
            "mean_top1_vs_top2_cluster_margin": round(float(np.mean(margins)), 4),
            "handling_strategy": (
                "Articles with centroid cosine similarity >= 0.30 are flagged as 'core_member'; "
                "articles below 0.30 (multi-topic or peripheral stories) are assigned to their maximum-similarity "
                "semantic centroid and flagged as 'boundary_member' in cluster_status so downstream sampling "
                "(Step 7 Cluster Labeling) draws strictly from high-confidence core members."
            ),
        }

        return cluster_ids, assigned_confidences, margins, norm_centroids, uncertainty_summary
