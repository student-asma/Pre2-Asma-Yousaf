"""
Transformer Classification Architecture & Dataset Wrapper (Model/model.py)
Supports any HuggingFace Encoder-Only Transformer (DistilBERT, BERT, RoBERTa)
with Title + Summary input preparation, tokenization, and confidence-scored inference.
"""

from typing import Any, Dict, Tuple

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from Model.dataset import NewsClassificationDataset, format_title_summary_input


def build_transformer_model_and_tokenizer(
    pretrained_name: str,
    id2label: Dict[int, str],
    label2id: Dict[str, int],
) -> Tuple[Any, Any]:
    """Loads a pre-trained Encoder-Only Transformer classifier and its tokenizer."""
    tokenizer = AutoTokenizer.from_pretrained(pretrained_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained_name,
        num_labels=len(id2label),
        id2label={int(k): str(v) for k, v in id2label.items()},
        label2id={str(k): int(v) for k, v in label2id.items()},
    )
    return model, tokenizer


@torch.no_grad()
def predict_single_article(
    model: Any,
    tokenizer: Any,
    title: str,
    summary: str,
    device: torch.device,
    max_length: int = 192,
) -> Dict[str, Any]:
    """Predicts news category, category ID, confidence score, and class probabilities."""
    model.eval()
    text = format_title_summary_input(title, summary)
    enc = tokenizer(
        text,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    input_ids = enc["input_ids"].to(device)
    attention_mask = enc["attention_mask"].to(device)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    probs = torch.softmax(outputs.logits, dim=-1).squeeze(0).cpu().numpy()
    pred_id = int(np.argmax(probs))
    confidence = float(probs[pred_id])

    id2label = model.config.id2label
    pred_label = id2label.get(pred_id, id2label.get(str(pred_id), f"Class_{pred_id}"))

    class_probabilities = {
        str(id2label.get(i, id2label.get(str(i), f"Class_{i}"))): round(float(probs[i]), 4)
        for i in range(len(probs))
    }

    return {
        "predicted_category": str(pred_label),
        "predicted_category_id": pred_id,
        "confidence_score": round(confidence, 4),
        "class_probabilities": class_probabilities,
    }
