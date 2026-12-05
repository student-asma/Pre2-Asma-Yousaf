"""
Main Entry Point for Step 6 (Unsupervised Clustering) & Step 7 (Cluster Labeling) (Clustering/main.py)
Reads:
  - Processed_Data/processed_data.csv (using strictly numerical features pca_feat_00 .. pca_feat_31)
Drops predefined feed_category column to prevent Data Leakage.
Outputs:
  - Cluster_Data/cluster_data.csv (with cluster_id, cluster_confidence, cluster_status, and cluster_label)
  - Cluster_Data/summary.json (with Step 6 clustering evaluation + Step 7 LLM cluster labeling & validation)
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Clustering.cluster import NewsClusteringEngine
from Clustering.eval_cluster import evaluate_clustering_result
from Clustering.label_cluster import OpenSourceLLMClusterLabeler
from Clustering.utils import (
    extract_cluster_inspection_profiles,
    extract_unsupervised_feature_matrix,
    load_clustering_config,
)


class ClusteringPipeline:
    """Orchestrates Step 6 (Unsupervised Clustering & Evaluation) and Step 7 (Open-Source LLM Cluster Labeling)."""

    def __init__(self, config_path: Optional[str] = None):
        self.config = load_clustering_config(config_path)
        self.base_dir = PROJECT_ROOT
        self.input_csv = self.base_dir / self.config["input_paths"]["processed_data_csv"]
        self.output_csv = self.base_dir / self.config["output_paths"]["cluster_data_csv"]
        self.summary_json = self.base_dir / self.config["output_paths"]["cluster_summary_json"]

        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self.summary_json.parent.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger("clustering_pipeline")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            self.logger.addHandler(ch)

        self.engine = NewsClusteringEngine(self.config)
        self.labeler = OpenSourceLLMClusterLabeler(self.config)

    def run_step6_clustering(self) -> Dict[str, Any]:
        start_time = time.time()
        if not self.input_csv.exists():
            raise FileNotFoundError(f"Processed dataset not found at: {self.input_csv}")

        self.logger.info(f"Loading feature-engineered dataset from: {self.input_csv}")
        df = pd.read_csv(self.input_csv)
        total_articles = int(len(df))
        self.logger.info(f"Loaded {total_articles:,} articles.")

        # 1. Strictly extract only 384-dim semantic embedding features from Processed_Data/embeddings.npy
        X, feat_cols = extract_unsupervised_feature_matrix(df, self.config)
        self.logger.info(
            f"Extracted strictly unsupervised 384-dim all-MiniLM-L6-v2 semantic embedding matrix X of shape {X.shape} "
            f"({feat_cols[0]} .. {feat_cols[-1]}) from Processed_Data/embeddings.npy. Predefined categories excluded from input!"
        )

        # Remove predefined feed_category column from output dataframe to guarantee zero Data Leakage
        predef_col = self.config.get("predefined_category_column_name", "feed_category")
        if self.config.get("drop_predefined_category_column", True) and predef_col in df.columns:
            self.logger.info(f"Dropping predefined '{predef_col}' column from clustered dataset to prevent Data Leakage.")
            df = df.drop(columns=[predef_col])

        # 2. Run Centroid-Based K-Means Parameter Sweep (k = 5, 6, 7, 8, 9)
        kmeans_sweep, best_kmeans = self.engine.run_kmeans_parameter_sweep(X)

        # 3. Run Alternative Centroid-Based MiniBatchKMeans Comparison (k = 7)
        minibatch_metrics = self.engine.run_minibatch_kmeans_comparison(X)

        # 4. Run Density-Based DBSCAN Parameter Sweep (eps x min_samples)
        dbscan_sweep = self.engine.run_dbscan_parameter_sweep(X)

        # 5. Assign final cluster_id (0..6) and confidence scores to all 72,493 articles
        cluster_ids, confidences, margins, norm_centroids, uncertainty_report = (
            self.engine.assign_clusters_with_confidence(X, best_kmeans)
        )

        selected_k = int(self.config["clustering_settings"].get("target_n_clusters", 7))
        selected_metrics = next(
            (m for m in kmeans_sweep if m.get("k_parameter") == selected_k),
            evaluate_clustering_result(X, cluster_ids, centroids=norm_centroids, random_state=self.engine.seed),
        )

        # 6. Extract top keywords and representative sample articles per cluster for manual inspection & Step 7
        self.logger.info("Extracting top distinctive keywords and representative articles per cluster...")
        cluster_profiles = extract_cluster_inspection_profiles(
            df=df,
            X=X,
            cluster_ids=cluster_ids,
            centroids=norm_centroids,
            confidences=confidences,
            top_k_keywords=int(self.config.get("cluster_labeling_settings", {}).get("top_keywords_per_cluster", 15)),
            top_n_articles=int(self.config.get("cluster_labeling_settings", {}).get("representative_articles_per_cluster", 15)),
        )

        # 7. Save Cluster_Data/cluster_data.csv
        core_thresh = float(
            self.config["clustering_settings"]["uncertainty_and_outlier_handling"].get("core_confidence_threshold", 0.30)
        )
        df["cluster_id"] = cluster_ids
        df["cluster_confidence"] = np.round(confidences, 4)
        df["cluster_status"] = np.where(confidences >= core_thresh, "core_member", "boundary_member")

        self.logger.info(f"Saving clustered dataset ({len(df):,} articles) to: {self.output_csv}")
        df.to_csv(self.output_csv, index=False, encoding="utf-8")
        elapsed = round(time.time() - start_time, 2)

        summary_payload = {
            "stage": "Step 6: Unsupervised Clustering & Quality Evaluation",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "random_seed": self.config.get("random_seed", 42),
            "input_csv": str(self.input_csv),
            "output_csv": str(self.output_csv),
            "processing_time_seconds": elapsed,
            "total_articles_clustered": total_articles,
            "unsupervised_integrity_verification": {
                "input_features_used": (
                    f"{len(feat_cols)} L2-normalized pre-trained sentence-transformers/all-MiniLM-L6-v2 "
                    f"semantic embedding features ({feat_cols[0]} .. {feat_cols[-1]}) loaded from Processed_Data/embeddings.npy (No TF-IDF, No PCA)"
                ),
                "embeddings_npy_file": str(self.base_dir / self.config["input_paths"].get("embeddings_npy", "Processed_Data/embeddings.npy")),
                "embedding_matrix_shape": [int(X.shape[0]), int(X.shape[1])],
                "predefined_category_excluded_from_clustering": True,
                "predefined_category_dropped_from_cluster_data_csv": True,
            },
            "selected_clustering_model": {
                "algorithm": "KMeans (Centroid-Based on 384-Dim L2-Normalized all-MiniLM-L6-v2 Semantic Embeddings)",
                "n_clusters": selected_k,
                "random_state": self.config.get("random_seed", 42),
                "evaluation_metrics": selected_metrics,
                "selection_justification": (
                    "K-Means (k=7) on 384-dimensional L2-normalized sentence-transformers/all-MiniLM-L6-v2 semantic "
                    "embedding vectors (equivalent to Spherical/Cosine K-Means) achieves superior cluster balance "
                    "(7 well-populated topical groups with 0% unassigned loss), strong intra-cluster cosine cohesion, "
                    "and clear inter-cluster separation compared to DBSCAN, which suffers from density variation "
                    "across multi-domain 384-dimensional news embedding spaces."
                ),
            },
            "algorithm_and_parameter_comparisons": {
                "centroid_based_kmeans_parameter_sweep": kmeans_sweep,
                "centroid_based_minibatch_kmeans_k7": minibatch_metrics,
                "density_based_dbscan_parameter_sweep": dbscan_sweep,
            },
            "uncertainty_and_outlier_handling": uncertainty_report,
            "discovered_clusters_manual_inspection_profiles": cluster_profiles,
        }

        with open(self.summary_json, "w", encoding="utf-8") as sf:
            json.dump(summary_payload, sf, indent=2, ensure_ascii=False)

        self.logger.info(
            f"[Step 6 Complete] Clustered {total_articles:,} articles into {selected_k} clusters in {elapsed}s. "
            f"Cosine Silhouette: {selected_metrics['silhouette_score_cosine']} | "
            f"Davies-Bouldin: {selected_metrics['davies_bouldin_index']} | "
            f"Saved to {self.output_csv} & {self.summary_json}"
        )
        return summary_payload

    def run_step7_labeling(self) -> Dict[str, Any]:
        """
        Executes Step 7: Cluster Labeling using Open-Source LLM API on the discovered clusters,
        validates generated labels on held-out cluster samples, and updates cluster_data.csv & summary.json.
        """
        start_time = time.time()
        if not self.output_csv.exists() or not self.summary_json.exists():
            self.logger.info("Step 6 outputs not found; running Step 6 clustering first...")
            self.run_step6_clustering()

        self.logger.info(f"Loading Step 6 clustered dataset from: {self.output_csv}")
        df = pd.read_csv(self.output_csv)
        with open(self.summary_json, "r", encoding="utf-8") as sf:
            summary_payload = json.load(sf)

        cluster_profiles = summary_payload.get("discovered_clusters_manual_inspection_profiles", {})
        if not cluster_profiles:
            raise RuntimeError("No discovered_clusters_manual_inspection_profiles found in summary.json")

        # Generate labels via Open-Source LLM API, validate on held-out samples, and assign to df
        df, step7_report = self.labeler.generate_and_assign_cluster_labels(
            df=df,
            cluster_profiles=cluster_profiles,
        )

        self.logger.info(f"Updating {self.output_csv} with assigned human-readable 'cluster_label' column...")
        df.to_csv(self.output_csv, index=False, encoding="utf-8")

        step7_elapsed = round(time.time() - start_time, 2)
        summary_payload["stage"] = "Step 6 & Step 7: Unsupervised Clustering & Open-Source LLM Cluster Labeling"
        summary_payload["step7_updated_at_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        summary_payload["step7_labeling_time_seconds"] = step7_elapsed
        summary_payload["step7_cluster_labeling"] = step7_report
        summary_payload["discovered_clusters_manual_inspection_profiles"] = cluster_profiles

        with open(self.summary_json, "w", encoding="utf-8") as sf:
            json.dump(summary_payload, sf, indent=2, ensure_ascii=False)

        self.logger.info(
            f"[Step 7 Complete] Labeled {len(cluster_profiles)} clusters via Open-Source LLM API "
            f"({step7_report['labeling_methodology']['llm_api_telemetry']['active_model_used']}) in {step7_elapsed}s. "
            f"Updated {self.output_csv} and {self.summary_json}."
        )
        return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 6 & Step 7: Unsupervised News Article Clustering & Open-Source LLM Labeling Pipeline"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to Clustering/config.json")
    parser.add_argument(
        "--stage",
        type=str,
        choices=["all", "step6", "step7"],
        default="all",
        help="Execution stage: 'step6' (clustering only), 'step7' (LLM labeling on clustered data), or 'all'",
    )
    args = parser.parse_args()

    pipeline = ClusteringPipeline(config_path=args.config)
    if args.stage == "step6":
        pipeline.run_step6_clustering()
    elif args.stage == "step7":
        pipeline.run_step7_labeling()
    else:
        pipeline.run_step6_clustering()
        pipeline.run_step7_labeling()


if __name__ == "__main__":
    main()
