"""
Multi-Encoder Transformer Training & Checkpoint Management Module (Model/train.py)
Fine-tunes candidate Encoder-Only Transformers (DistilBERT, BERT, RoBERTa) on Title + Summary,
monitors Train/Validation Loss, Accuracy & Macro-F1, applies AdamW + Linear Warmup/Decay +
Gradient Clipping + Early Stopping + AMP FP16, saves checkpoints, and preserves the Best Model.
"""

import json
import logging
import os
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from Model.dataset import NewsClassificationDataset
from Model.eval import compute_classification_metrics
from Model.model import build_transformer_model_and_tokenizer


def set_global_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TransformerTrainer:
    """Trains, monitors, checkpoints, and compares multiple Encoder-Only Transformer models."""

    def __init__(self, config: Dict[str, Any], base_dir: Path):
        self.config = config
        self.base_dir = Path(base_dir)
        self.logger = logging.getLogger("model_training_pipeline")
        self.seed = int(config.get("random_seed", 42))
        set_global_seed(self.seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.hp = config.get("training_hyperparameters", {})
        self.text_cfg = config.get("text_input_settings", {})
        self.out_cfg = config.get("output_paths", {})

        self.result_dir = self.base_dir / self.out_cfg.get("model_result_dir", "Model_Result")
        self.checkpoints_dir = self.base_dir / self.out_cfg.get("checkpoints_dir", "Model_Result/checkpoints")
        self.best_model_dir = self.base_dir / self.out_cfg.get("best_model_dir", "Model_Result/best_model")
        self.result_dir.mkdir(parents=True, exist_ok=True)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    @torch.no_grad()
    def evaluate_loader(
        self,
        model: Any,
        loader: DataLoader,
        id2label: Dict[int, str],
    ) -> Tuple[float, Dict[str, Any]]:
        model.eval()
        total_loss = 0.0
        all_preds: List[int] = []
        all_labels: List[int] = []

        use_amp = bool(self.hp.get("use_fp16_if_cuda", True)) and self.device.type == "cuda"

        for batch in loader:
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                loss = outputs.loss
                logits = outputs.logits

            total_loss += float(loss.item()) * len(labels)
            preds = torch.argmax(logits, dim=-1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

        avg_loss = total_loss / max(1, len(all_labels))
        metrics = compute_classification_metrics(np.array(all_labels), np.array(all_preds), id2label)
        return round(avg_loss, 4), metrics

    def train_single_encoder(
        self,
        model_spec: Dict[str, str],
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        id2label: Dict[int, str],
        label2id: Dict[str, int],
    ) -> Dict[str, Any]:
        """Fine-tunes one Encoder-Only Transformer model with checkpoints and early stopping."""
        short_name = model_spec["short_name"]
        pretrained_name = model_spec["pretrained_name"]
        arch_type = model_spec.get("architecture_type", "Encoder-Only Transformer")

        print(f"\n{'='*70}")
        print(f"Training Encoder Model: {pretrained_name} ({arch_type}) on {self.device}")
        print(f"{'='*70}")

        set_global_seed(self.seed)
        model_start = time.time()

        model, tokenizer = build_transformer_model_and_tokenizer(pretrained_name, id2label, label2id)
        model.to(self.device)

        title_col = self.text_cfg.get("title_column", "Title")
        summary_col = self.text_cfg.get("summary_column", "Summary")
        target_col = self.text_cfg.get("target_id_column", "cluster_id")
        max_len = int(self.text_cfg.get("max_seq_length", 192))

        train_ds = NewsClassificationDataset(
            train_df[title_col].tolist(),
            train_df[summary_col].tolist(),
            train_df[target_col].tolist(),
            tokenizer=tokenizer,
            max_length=max_len,
        )
        val_ds = NewsClassificationDataset(
            val_df[title_col].tolist(),
            val_df[summary_col].tolist(),
            val_df[target_col].tolist(),
            tokenizer=tokenizer,
            max_length=max_len,
        )

        batch_size = int(self.hp.get("batch_size", 32))
        eval_bs = int(self.hp.get("eval_batch_size", 64))
        num_workers = int(self.hp.get("num_workers", 2))
        pin_mem = self.device.type == "cuda"

        train_loader = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_mem
        )
        val_loader = DataLoader(
            val_ds, batch_size=eval_bs, shuffle=False, num_workers=num_workers, pin_memory=pin_mem
        )

        num_epochs = int(self.hp.get("num_epochs", 3))
        lr = float(self.hp.get("learning_rate", 2e-5))
        weight_decay = float(self.hp.get("weight_decay", 0.01))
        warmup_ratio = float(self.hp.get("warmup_ratio", 0.10))
        max_grad_norm = float(self.hp.get("max_grad_norm", 1.0))
        patience = int(self.hp.get("early_stopping_patience", 2))

        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_params = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_grouped_params, lr=lr)
        total_steps = len(train_loader) * num_epochs
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        use_amp = bool(self.hp.get("use_fp16_if_cuda", True)) and self.device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        label_smoothing = float(self.hp.get("label_smoothing", 0.05))
        criterion = torch.nn.CrossEntropyLoss(label_smoothing=label_smoothing)
        print(f"  Using CrossEntropyLoss(label_smoothing={label_smoothing})")

        model_ckpt_dir = self.checkpoints_dir / short_name
        model_ckpt_dir.mkdir(parents=True, exist_ok=True)
        best_local_ckpt = model_ckpt_dir / "best_checkpoint"

        best_val_f1 = -1.0
        best_val_acc = -1.0
        best_train_acc = -1.0
        best_val_loss = float("inf")
        best_epoch = 0
        no_improve_epochs = 0
        history: List[Dict[str, Any]] = []

        for epoch in range(1, num_epochs + 1):
            ep_start = time.time()
            model.train()
            running_loss = 0.0
            correct_train = 0
            seen = 0

            for step, batch in enumerate(train_loader, start=1):
                optimizer.zero_grad(set_to_none=True)
                input_ids = batch["input_ids"].to(self.device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(self.device, non_blocking=True)
                labels = batch["labels"].to(self.device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                    loss = criterion(outputs.logits, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

                running_loss += float(loss.item()) * len(labels)
                preds_tr = torch.argmax(outputs.logits.detach(), dim=-1)
                correct_train += int((preds_tr == labels).sum().item())
                seen += len(labels)

                if step % 400 == 0 or step == len(train_loader):
                    print(
                        f"  [{short_name}] Epoch {epoch}/{num_epochs} | Step {step}/{len(train_loader)} "
                        f"| Train Loss: {running_loss / max(1, seen):.4f} | Train Acc: {correct_train / max(1, seen)*100:.2f}%"
                    )

            train_loss = round(running_loss / max(1, seen), 4)
            train_acc = round(correct_train / max(1, seen), 4)
            val_loss, val_metrics = self.evaluate_loader(model, val_loader, id2label)
            ep_time = round(time.time() - ep_start, 2)

            ep_record = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_weighted_f1": val_metrics["weighted_f1"],
                "val_macro_precision": val_metrics["macro_precision"],
                "val_macro_recall": val_metrics["macro_recall"],
                "epoch_time_seconds": ep_time,
            }
            history.append(ep_record)

            print(
                f"  -> Epoch {epoch}/{num_epochs} Summary ({ep_time}s): Train Loss={train_loss:.4f} | "
                f"Train Acc={train_acc*100:.2f}% | Val Loss={val_loss:.4f} | "
                f"Val Acc={val_metrics['accuracy']*100:.2f}% | Val Macro-F1={val_metrics['macro_f1']*100:.2f}%"
            )

            # Save intermediate checkpoint metadata
            epoch_ckpt_meta = model_ckpt_dir / f"epoch_{epoch}_metrics.json"
            with open(epoch_ckpt_meta, "w", encoding="utf-8") as ef:
                json.dump(ep_record, ef, indent=2)

            # Preserve best checkpoint for this encoder model
            if val_metrics["macro_f1"] > best_val_f1:
                best_val_f1 = val_metrics["macro_f1"]
                best_val_acc = val_metrics["accuracy"]
                best_train_acc = train_acc
                best_val_loss = val_loss
                best_epoch = epoch
                no_improve_epochs = 0
                if best_local_ckpt.exists():
                    shutil.rmtree(best_local_ckpt)
                best_local_ckpt.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_local_ckpt))
                tokenizer.save_pretrained(str(best_local_ckpt))
                print(f"     [Checkpoint Saved] New best {short_name} model at Epoch {epoch} -> {best_local_ckpt}")
            else:
                no_improve_epochs += 1
                if no_improve_epochs >= patience:
                    print(f"     [Early Stopping] No improvement for {patience} epochs. Stopping {short_name}.")
                    break

        total_time = round(time.time() - model_start, 2)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return {
            "short_name": short_name,
            "pretrained_name": pretrained_name,
            "architecture_type": arch_type,
            "num_epochs_configured": num_epochs,
            "best_epoch": best_epoch,
            "best_train_accuracy": round(best_train_acc, 4),
            "best_val_accuracy": round(best_val_acc, 4),
            "best_val_macro_f1": round(best_val_f1, 4),
            "best_val_loss": round(best_val_loss, 4),
            "training_time_seconds": total_time,
            "checkpoint_path": str(best_local_ckpt),
            "epoch_history": history,
        }

    def train_and_compare_all_encoders(
        self,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame,
        id2label: Dict[int, str],
        label2id: Dict[str, int],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Trains all configured Encoder-Only models, compares them, and copies the Winner to best_model/."""
        candidates = self.config.get("candidate_encoder_models", [])
        results: List[Dict[str, Any]] = []

        for spec in candidates:
            res = self.train_single_encoder(spec, train_df, val_df, id2label, label2id)
            results.append(res)

        # Select winning encoder by highest Validation Macro-F1 (tie-break by Accuracy)
        winner = max(results, key=lambda r: (r["best_val_macro_f1"], r["best_val_accuracy"]))

        if self.best_model_dir.exists():
            shutil.rmtree(self.best_model_dir)
        shutil.copytree(winner["checkpoint_path"], self.best_model_dir)

        comparison_path = self.base_dir / self.out_cfg.get(
            "comparison_report_json", "Model_Result/model_comparison.json"
        )
        with open(comparison_path, "w", encoding="utf-8") as cf:
            json.dump(
                {
                    "selection_criterion": "Highest Validation Macro-F1 (tie-break: Validation Accuracy)",
                    "winning_model": winner,
                    "all_encoder_models_comparison": results,
                },
                cf,
                indent=2,
            )

        print(f"\n{'*'*70}")
        print(
            f"BEST ENCODER SELECTED: {winner['pretrained_name']} | "
            f"Val Macro-F1: {winner['best_val_macro_f1']*100:.2f}% | "
            f"Val Accuracy: {winner['best_val_accuracy']*100:.2f}%"
        )
        print(f"Preserved in: {self.best_model_dir}")
        print(f"{'*'*70}")
        return results, winner
