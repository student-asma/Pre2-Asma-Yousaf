"""
PyTorch Dataset & Text Input Preparation Module (Model/dataset.py)
Handles combining Article Title and generated Summary and tokenizing sequences
for Encoder-Only Transformer classification models (DistilBERT, BERT, RoBERTa).
"""

from typing import Any, Dict, List

import torch
from torch.utils.data import Dataset


def format_title_summary_input(title: str, summary: str) -> str:
    """Combines article Title and Summary into a clean, uniform text input."""
    t = str(title).strip() if title is not None else ""
    s = str(summary).strip() if summary is not None else ""
    if t and s:
        return f"{t} — {s}"
    return t or s or "News article."


class NewsClassificationDataset(Dataset):
    """PyTorch Dataset returning tokenized Title + Summary sequences and integer labels."""

    def __init__(
        self,
        titles: List[str],
        summaries: List[str],
        labels: List[int],
        tokenizer: Any,
        max_length: int = 192,
    ):
        self.texts = [format_title_summary_input(t, s) for t, s in zip(titles, summaries)]
        self.labels = [int(y) for y in labels]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }
