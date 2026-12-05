"""
Model Testing & Inference Module (Model/test.py)
Loads the best-performing fine-tuned Transformer model from Model_Result/best_model/,
evaluates it on the unseen Test Set (Train-Test_Data/test.csv), and saves:
  - Model_Result/test_predictions.csv (predicted_category, predicted_id, confidence_score)
  - Model_Result/test_evaluation_report.json
  - Model_Result/confusion_matrix.png
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from Model.dataset import NewsClassificationDataset
from Model.eval import compute_classification_metrics, plot_confusion_matrix_heatmap


class TransformerTester:
    """Evaluates the saved Best Transformer Classifier on the held-out Test dataset."""

    def __init__(self, config: Dict[str, Any], base_dir: Path):
        self.config = config
        self.base_dir = Path(base_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hp = config.get("training_hyperparameters", {})
        self.text_cfg = config.get("text_input_settings", {})
        self.out_cfg = config.get("output_paths", {})

        self.best_model_dir = self.base_dir / self.out_cfg.get("best_model_dir", "Model_Result/best_model")
        self.result_dir = self.base_dir / self.out_cfg.get("model_result_dir", "Model_Result")
        self.result_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def evaluate_test_set(
        self,
        test_df: pd.DataFrame,
        id2label: Dict[int, str],
        plot_cm: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        start_time = time.time()
        print(f"\nLoading Best Model from: {self.best_model_dir} on {self.device}...")
        tokenizer = AutoTokenizer.from_pretrained(str(self.best_model_dir))
        model = AutoModelForSequenceClassification.from_pretrained(str(self.best_model_dir))
        model.to(self.device)
        model.eval()

        title_col = self.text_cfg.get("title_column", "Title")
        summary_col = self.text_cfg.get("summary_column", "Summary")
        target_col = self.text_cfg.get("target_id_column", "cluster_id")
        max_len = int(self.text_cfg.get("max_seq_length", 192))
        eval_bs = int(self.hp.get("eval_batch_size", 64))

        test_ds = NewsClassificationDataset(
            test_df[title_col].tolist(),
            test_df[summary_col].tolist(),
            test_df[target_col].tolist(),
            tokenizer=tokenizer,
            max_length=max_len,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=eval_bs,
            shuffle=False,
            num_workers=int(self.hp.get("num_workers", 2)),
            pin_memory=(self.device.type == "cuda"),
        )

        all_preds: List[int] = []
        all_confs: List[float] = []
        all_labels: List[int] = []
        use_amp = bool(self.hp.get("use_fp16_if_cuda", True)) and self.device.type == "cuda"

        for batch in test_loader:
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            labels = batch["labels"]

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            pred_ids = np.argmax(probs, axis=-1)
            confs = np.max(probs, axis=-1)

            all_preds.extend(pred_ids.tolist())
            all_confs.extend(confs.tolist())
            all_labels.extend(labels.numpy().tolist())

        metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds), id2label)
        elapsed = round(time.time() - start_time, 2)

        pred_df = pd.DataFrame({
            "article_id": test_df["article_id"].values,
            "Title": test_df[title_col].values,
            "true_category_id": all_labels,
            "true_category": [id2label[int(i)] for i in all_labels],
            "predicted_category_id": all_preds,
            "predicted_category": [id2label[int(i)] for i in all_preds],
            "confidence_score": np.round(all_confs, 4),
            "is_correct": [int(t == p) for t, p in zip(all_labels, all_preds)],
        })

        pred_csv = self.base_dir / self.out_cfg.get("test_predictions_csv", "Model_Result/test_predictions.csv")
        pred_df.to_csv(pred_csv, index=False, encoding="utf-8")

        cm_path = self.result_dir / "confusion_matrix.png"
        if plot_cm:
            plot_confusion_matrix_heatmap(
                metrics["confusion_matrix"],
                metrics["label_names"],
                title="Step 9: Held-Out Test Set Confusion Matrix (Counts & % Recall)",
                save_path=cm_path,
            )

        report_payload = {
            "test_samples_evaluated": len(test_df),
            "inference_time_seconds": elapsed,
            "mean_prediction_confidence": round(float(np.mean(all_confs)), 4),
            "test_accuracy": metrics["accuracy"],
            "test_macro_f1": metrics["macro_f1"],
            "test_weighted_f1": metrics["weighted_f1"],
            "test_macro_precision": metrics["macro_precision"],
            "test_macro_recall": metrics["macro_recall"],
            "per_class_report": metrics["per_class_report"],
            "confusion_matrix": metrics["confusion_matrix"],
            "label_names": metrics["label_names"],
            "predictions_csv": str(pred_csv),
            "confusion_matrix_plot": str(cm_path),
        }

        report_json = self.base_dir / self.out_cfg.get("test_report_json", "Model_Result/test_evaluation_report.json")
        with open(report_json, "w", encoding="utf-8") as rf:
            json.dump(report_payload, rf, indent=2, ensure_ascii=False)

        print(
            f"[Test Evaluation Complete in {elapsed}s] "
            f"Test Accuracy: {metrics['accuracy']*100:.2f}% | "
            f"Test Macro-F1: {metrics['macro_f1']*100:.2f}% | "
            f"Mean Confidence: {report_payload['mean_prediction_confidence']*100:.2f}%"
        )
        return pred_df, report_payload
