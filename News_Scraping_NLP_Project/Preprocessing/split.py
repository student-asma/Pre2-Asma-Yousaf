"""
Step 8: Stratified Dataset Splitting (Preprocessing/split.py)
Splits Cluster_Data/cluster_data.csv into non-overlapping Train (70%), Validation (15%),
and Test (15%) sets using stratified sampling on `cluster_id` with fixed random seed (42).
Outputs:
  - Train-Test_Data/train.csv
  - Train-Test_Data/val.csv
  - Train-Test_Data/test.csv
  - Train-Test_Data/summary.json
"""

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from sklearn.model_selection import train_test_split


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("preprocessing_split")
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        )
        logger.addHandler(handler)
    return logger


def compute_split_distribution(
    df_split: pd.DataFrame, stratify_col: str, label_col: str
) -> Dict[str, Any]:
    total = max(1, len(df_split))
    counts = df_split[stratify_col].value_counts().sort_index()
    id_to_label = (
        df_split[[stratify_col, label_col]]
        .drop_duplicates()
        .set_index(stratify_col)[label_col]
        .to_dict()
    )
    dist = {}
    for cid, cnt in counts.items():
        cid_int = int(cid)
        dist[f"cluster_{cid_int}"] = {
            "cluster_id": cid_int,
            "cluster_label": str(id_to_label.get(cid, "")),
            "count": int(cnt),
            "percentage": round((int(cnt) / total) * 100.0, 2),
        }
    return dist


def run_stratified_split() -> Dict[str, Any]:
    start_time = time.time()
    logger = setup_logger()

    project_root = Path(__file__).resolve().parent.parent
    config_path = Path(__file__).resolve().parent / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    split_cfg = config.get("split_settings", {})
    input_csv = project_root / split_cfg.get("input_csv", "Cluster_Data/cluster_data.csv")
    output_dir = project_root / split_cfg.get("output_dir", "Train-Test_Data")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ratio = float(split_cfg.get("train_ratio", 0.70))
    val_ratio = float(split_cfg.get("val_ratio", 0.15))
    test_ratio = float(split_cfg.get("test_ratio", 0.15))
    stratify_col = split_cfg.get("stratify_column", "cluster_id")
    label_col = split_cfg.get("label_column", "cluster_label")
    random_seed = int(split_cfg.get("random_seed", 42))

    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    logger.info(f"Loading clustered dataset from: {input_csv}")
    df = pd.read_csv(input_csv)
    total_rows = len(df)
    logger.info(f"Loaded {total_rows:,} articles with {len(df.columns)} columns.")

    # Integrity checks prior to splitting
    if df[stratify_col].isnull().any() or df[label_col].isnull().any():
        raise ValueError("Missing values detected in cluster_id or cluster_label.")
    if df["article_id"].duplicated().any():
        raise ValueError("Duplicate article_id values detected in cluster_data.csv.")

    # Step 1: Split into Train (70%) and Temp (30%)
    temp_ratio = 1.0 - train_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df[stratify_col],
        random_state=random_seed,
    )

    # Step 2: Split Temp (30%) into Validation (15%) and Test (15%)
    relative_test_size = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test_size,
        stratify=temp_df[stratify_col],
        random_state=random_seed,
    )

    # Verify zero overlap / zero data leakage across splits
    train_ids = set(train_df["article_id"])
    val_ids = set(val_df["article_id"])
    test_ids = set(test_df["article_id"])

    assert len(train_ids & val_ids) == 0, "Data leakage: Train & Val overlap!"
    assert len(train_ids & test_ids) == 0, "Data leakage: Train & Test overlap!"
    assert len(val_ids & test_ids) == 0, "Data leakage: Val & Test overlap!"
    assert len(train_df) + len(val_df) + len(test_df) == total_rows, "Row count mismatch!"

    train_csv = output_dir / "train.csv"
    val_csv = output_dir / "val.csv"
    test_csv = output_dir / "test.csv"
    summary_json = output_dir / "summary.json"

    logger.info(f"Saving train split ({len(train_df):,} rows) -> {train_csv}")
    train_df.to_csv(train_csv, index=False, encoding="utf-8")

    logger.info(f"Saving validation split ({len(val_df):,} rows) -> {val_csv}")
    val_df.to_csv(val_csv, index=False, encoding="utf-8")

    logger.info(f"Saving test split ({len(test_df):,} rows) -> {test_csv}")
    test_df.to_csv(test_csv, index=False, encoding="utf-8")

    elapsed = round(time.time() - start_time, 2)

    label_mapping = (
        df[[stratify_col, label_col]]
        .drop_duplicates()
        .sort_values(by=stratify_col)
        .set_index(stratify_col)[label_col]
        .to_dict()
    )
    label_mapping_str = {str(int(k)): str(v) for k, v in label_mapping.items()}

    summary_payload = {
        "stage": "Step 8: Stratified Train / Validation / Test Dataset Splitting",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "processing_time_seconds": elapsed,
        "random_seed": random_seed,
        "stratify_column": stratify_col,
        "target_label_column": label_col,
        "input_dataset": str(input_csv),
        "total_articles": total_rows,
        "split_ratios_configured": {
            "train": train_ratio,
            "val": val_ratio,
            "test": test_ratio,
        },
        "split_sizes": {
            "train_count": len(train_df),
            "train_percentage": round((len(train_df) / total_rows) * 100.0, 2),
            "val_count": len(val_df),
            "val_percentage": round((len(val_df) / total_rows) * 100.0, 2),
            "test_count": len(test_df),
            "test_percentage": round((len(test_df) / total_rows) * 100.0, 2),
        },
        "zero_data_leakage_verification": {
            "train_val_overlap": 0,
            "train_test_overlap": 0,
            "val_test_overlap": 0,
            "unique_article_ids_preserved": True,
            "all_rows_accounted_for": True,
        },
        "class_id_to_label_mapping": label_mapping_str,
        "per_split_class_distribution": {
            "train": compute_split_distribution(train_df, stratify_col, label_col),
            "validation": compute_split_distribution(val_df, stratify_col, label_col),
            "test": compute_split_distribution(test_df, stratify_col, label_col),
        },
        "output_files": {
            "train_csv": str(train_csv),
            "val_csv": str(val_csv),
            "test_csv": str(test_csv),
            "summary_json": str(summary_json),
        },
    }

    with open(summary_json, "w", encoding="utf-8") as sf:
        json.dump(summary_payload, sf, indent=2, ensure_ascii=False)

    logger.info(
        f"[Step 8 Complete] Stratified split finished in {elapsed}s: "
        f"Train={len(train_df):,} | Val={len(val_df):,} | Test={len(test_df):,}. "
        f"Summary saved to {summary_json}."
    )
    return summary_payload


if __name__ == "__main__":
    run_stratified_split()
