"""
Reusable Utilities for Step 6 & Step 7 Clustering Module (Clustering/utils.py)
Handles configuration loading, reproducibility seed fixing, strict unsupervised feature
matrix extraction (dropping predefined feed_category to prevent Data Leakage),
and extracting top cluster keywords & representative articles for manual inspection.
"""

import json
import os
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


STOPWORDS = set(ENGLISH_STOP_WORDS) | {
    "said", "says", "told", "reported", "according", "year", "years",
    "new", "news", "time", "day", "days", "week", "month", "today",
    "yesterday", "monday", "tuesday", "wednesday", "thursday", "friday",
    "saturday", "sunday", "people", "like", "just", "make", "made",
    "also", "use", "used", "using", "way", "work", "going", "know", "come"
}


def set_reproducible_seed(seed: int = 42) -> None:
    """Fix random state across Python and NumPy for 100% reproducible clustering."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_clustering_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load Clustering/config.json and fix global random seed."""
    if config_path is None:
        config_path = str(Path(__file__).resolve().parent / "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    set_reproducible_seed(cfg.get("random_seed", 42))
    return cfg


def extract_unsupervised_feature_matrix(
    df: pd.DataFrame,
    config: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    """
    Extract strictly the 384-dimensional semantic embedding matrix from Processed_Data/embeddings.npy
    (or numerical feature columns in df).
    Guarantees zero Data Leakage by excluding feed_category, Source, Origin, etc.
    """
    project_root = Path(__file__).resolve().parent.parent
    npy_rel = config.get("input_paths", {}).get("embeddings_npy", "Processed_Data/embeddings.npy")
    npy_path = project_root / npy_rel
    if npy_path.exists():
        X = np.load(str(npy_path)).astype(np.float32)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        dim = int(X.shape[1])
        feat_cols = [f"emb_{i:03d}" for i in range(dim)]
        return X, feat_cols

    prefix = config.get("feature_columns_prefix", "emb_")
    feat_cols = sorted([c for c in df.columns if c.startswith(prefix)])
    if not feat_cols:
        feat_cols = sorted([c for c in df.columns if c.startswith("pca_feat_") or c.startswith("feat_")])
    if not feat_cols:
        raise ValueError("No embeddings.npy or numerical feature columns found in Processed_Data/")

    X = df[feat_cols].to_numpy(dtype=np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return X, feat_cols


def extract_cluster_inspection_profiles(
    df: pd.DataFrame,
    X: np.ndarray,
    cluster_ids: np.ndarray,
    centroids: np.ndarray,
    confidences: np.ndarray,
    top_k_keywords: int = 15,
    top_n_articles: int = 15,
) -> Dict[str, Dict[str, Any]]:
    """
    For each discovered cluster, extract:
    1. Cluster size and share (%)
    2. Mean intra-cluster confidence (cosine similarity to centroid)
    3. Top 15 distinctive TF-IDF keywords from Title + Summary
    4. Representative articles (closest to centroid + diverse high-confidence samples)
       for manual inspection (Step 6) and LLM Cluster Labeling (Step 7).
    """
    combined_texts = (
        df["Title"].fillna("").astype(str) + ". " + df["Summary"].fillna("").astype(str)
    ).tolist()

    vectorizer = TfidfVectorizer(
        max_features=8000,
        stop_words=list(STOPWORDS),
        ngram_range=(1, 2),
        min_df=5,
        max_df=0.80,
        sublinear_tf=True,
    )
    tfidf_mat = vectorizer.fit_transform(combined_texts)
    vocab = np.array(vectorizer.get_feature_names_out())

    unique_clusters = sorted(int(c) for c in np.unique(cluster_ids) if c >= 0)
    total_articles = len(df)
    profiles: Dict[str, Dict[str, Any]] = {}

    for cid in unique_clusters:
        mask = (cluster_ids == cid)
        indices = np.where(mask)[0]
        c_size = int(len(indices))
        if c_size == 0:
            continue

        # Top TF-IDF keywords in this cluster compared to corpus average
        cluster_tfidf_mean = np.asarray(tfidf_mat[indices].mean(axis=0)).ravel()
        top_kw_idx = np.argsort(cluster_tfidf_mean)[::-1][:top_k_keywords]
        top_keywords = [str(vocab[i]) for i in top_kw_idx]

        # Sort cluster members by closeness to centroid (confidence descending)
        c_confs = confidences[indices]
        sorted_local_order = np.argsort(c_confs)[::-1]
        sorted_global_indices = indices[sorted_local_order]

        # Pick 10 closest-to-centroid core articles + 5 diverse articles across the top 40% of the cluster
        core_count = min(10, c_size)
        core_indices = list(sorted_global_indices[:core_count])

        diverse_count = min(max(0, top_n_articles - core_count), max(0, c_size - core_count))
        diverse_indices: List[int] = []
        if diverse_count > 0:
            pool_end = max(core_count + diverse_count, int(c_size * 0.45))
            step = max(1, (pool_end - core_count) // diverse_count)
            diverse_indices = [
                int(sorted_global_indices[min(core_count + i * step, c_size - 1)])
                for i in range(diverse_count)
            ]

        sampled_indices = core_indices + [i for i in diverse_indices if i not in core_indices]
        representative_articles: List[Dict[str, Any]] = []
        for r_idx in sampled_indices[:top_n_articles]:
            row = df.iloc[int(r_idx)]
            representative_articles.append({
                "article_id": str(row.get("article_id", "")),
                "Title": str(row.get("Title", "")),
                "Summary": str(row.get("Summary", "")),
                "Source": str(row.get("Source", "")),
                "cosine_similarity_to_centroid": round(float(confidences[int(r_idx)]), 4),
            })

        profiles[f"cluster_{cid}"] = {
            "cluster_id": cid,
            "cluster_size": c_size,
            "percentage_of_dataset": round(100.0 * c_size / max(total_articles, 1), 2),
            "mean_intra_cluster_cosine_similarity": round(float(np.mean(c_confs)), 4),
            "min_member_cosine_similarity": round(float(np.min(c_confs)), 4),
            "max_member_cosine_similarity": round(float(np.max(c_confs)), 4),
            "top_distinctive_keywords": top_keywords,
            "representative_articles_sample": representative_articles,
        }

    return profiles
