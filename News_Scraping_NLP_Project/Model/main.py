"""
Main Entry Point for Step 9: Multi-Encoder Transformer Training & Evaluation (Model/main.py)
Orchestrates:
  1. Loading Stratified Train / Val / Test datasets from Train-Test_Data/
  2. Fine-tuning & Comparing DistilBERT, BERT, and RoBERTa Encoder-Only Transformers
  3. Preserving the Best-Performing Model in Model_Result/best_model/
  4. Evaluating Best Model on Unseen Test Set -> Model_Result/summary.json
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Model.test import TransformerTester
from Model.train import TransformerTrainer


def run_model_pipeline(base_dir: Path = PROJECT_ROOT) -> Dict[str, Any]:
    start_time = time.time()
    config_path = base_dir / "Model" / "config.json"
    with open(config_path, "r", encoding="utf-8") as cf:
        config = json.load(cf)

    in_cfg = config["input_paths"]
    train_df = pd.read_csv(base_dir / in_cfg["train_csv"])
    val_df = pd.read_csv(base_dir / in_cfg["val_csv"])
    test_df = pd.read_csv(base_dir / in_cfg["test_csv"])

    id_col = config["text_input_settings"]["target_id_column"]
    lbl_col = config["text_input_settings"]["target_label_column"]

    mapping_df = train_df[[id_col, lbl_col]].drop_duplicates().sort_values(by=id_col)
    id2label = {int(row[id_col]): str(row[lbl_col]) for _, row in mapping_df.iterrows()}
    label2id = {v: k for k, v in id2label.items()}

    trainer = TransformerTrainer(config, base_dir=base_dir)
    all_results, winner = trainer.train_and_compare_all_encoders(train_df, val_df, id2label, label2id)

    tester = TransformerTester(config, base_dir=base_dir)
    _, test_report = tester.evaluate_test_set(test_df, id2label, plot_cm=True)

    summary_payload = {
        "stage": config["stage"],
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "total_pipeline_time_seconds": round(time.time() - start_time, 2),
        "dataset_splits": {
            "train_count": len(train_df),
            "val_count": len(val_df),
            "test_count": len(test_df),
        },
        "id2label": {str(k): v for k, v in id2label.items()},
        "training_hyperparameters": config["training_hyperparameters"],
        "encoder_models_comparison": all_results,
        "selected_best_model": winner,
        "unseen_test_evaluation": test_report,
    }

    summary_path = base_dir / config["output_paths"]["summary_json"]
    with open(summary_path, "w", encoding="utf-8") as sf:
        json.dump(summary_payload, sf, indent=2, ensure_ascii=False)

    print(f"Complete Step 9 summary saved to: {summary_path}")
    return summary_payload


if __name__ == "__main__":
    run_model_pipeline()
