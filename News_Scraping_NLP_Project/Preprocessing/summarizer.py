"""
Step 3 & Step 4: Pure Google Gemini LLM API Batch Article Summarizer (Preprocessing/summarizer.py)
- Summarizes 100% of cleaned news articles (72,493 articles) using ONLY the Google Gemini LLM API
  (single method, zero non-LLM fallback).
- Uses a 4-Key Rotation Pool loaded strictly from the GEMINI_API_KEY environment variable
  (never hardcoded in source code or config.json) across active Gemini Flash-Lite models:
  models/gemini-3.1-flash-lite, models/gemini-3.5-flash-lite, models/gemini-flash-lite-latest.
- Combines Title + Description + Content (truncated to max_input_content_chars) per article.
- Enforces the <= 5 sentences constraint on every generated summary.
- Uses multi-pass missing-ID retry batches (60 -> 25 -> 10 -> 3) with exponential backoff on HTTP 429/503
  to guarantee 100% LLM API coverage across all 72,493 articles.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests


ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "vs.", "etc.",
    "inc.", "ltd.", "corp.", "co.", "st.", "ave.", "blvd.", "jan.", "feb.",
    "mar.", "apr.", "jun.", "jul.", "aug.", "sep.", "sept.", "oct.", "nov.", "dec.",
    "u.s.", "u.k.", "e.u.", "u.n.", "no.", "vol.", "rev.", "gen.", "col.", "lt.", "rep.", "sen.",
}


def load_preprocessing_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    if config_path is None:
        config_path = str(Path(__file__).resolve().parent / "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        return json.load(f)


def split_into_sentences(text: str) -> List[str]:
    """Splits prose text into clean sentences while respecting common English abbreviations."""
    if not text or not isinstance(text, str):
        return []
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []

    raw_parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(\[])", cleaned)
    sentences: List[str] = []
    buffer = ""

    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if buffer:
             candidate = f"{buffer} {part}"
        else:
            candidate = part

        words = candidate.split()
        last_word_lower = words[-1].lower().strip("\"'()") if words else ""
        if (
            last_word_lower in ABBREVIATIONS
            or re.match(r"^[a-zA-Z]\.$", last_word_lower)
            or len(candidate) < 25
        ):
            buffer = candidate
        else:
            sentences.append(candidate)
            buffer = ""

    if buffer:
        if sentences and len(buffer) < 35:
            sentences[-1] = f"{sentences[-1]} {buffer}"
        else:
            sentences.append(buffer)

    return [s.strip() for s in sentences if len(s.strip()) >= 12]


def enforce_five_sentence_limit(summary_text: str, max_sentences: int = 5) -> Tuple[str, int]:
    """
    Guarantees that a generated summary has at most `max_sentences` (<= 5) sentences
    and ends with proper terminal punctuation.
    """
    if not summary_text or not isinstance(summary_text, str):
        return "", 0

    cleaned = re.sub(r"\s+", " ", summary_text).strip()
    # Remove any accidental markdown bullet prefixes
    cleaned = re.sub(r"^[\-\*\•\d]+[\.\)\|\:]\s*", "", cleaned).strip()

    sentences = split_into_sentences(cleaned)
    if not sentences:
        if len(cleaned) >= 15:
            if cleaned[-1] not in ".!?":
                cleaned += "."
            return cleaned, 1
        return "", 0

    selected = sentences[:max_sentences]
    final_summary = " ".join(selected).strip()
    if final_summary and final_summary[-1] not in ".!?":
        final_summary += "."
    return final_summary, len(selected)


class GeminiBatchSummarizerClient:
    """
    Multi-Key Parallel Batch Summarizer using the Google Gemini API (generativelanguage.googleapis.com).
    Summarizes 100% of articles via live Gemini LLM API calls without any non-LLM fallback.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        api_cfg = config.get("llm_api_settings", {})
        rules_cfg = config.get("summarization_rules", {})

        self.provider = api_cfg.get(
            "provider", "Google Gemini API (Multi-Key Parallel Batch Summarization)"
        )
        self.endpoint = api_cfg.get(
            "api_endpoint", "https://generativelanguage.googleapis.com/v1beta"
        ).rstrip("/")
        self.model_name = api_cfg.get("model_name", "models/gemini-3.1-flash-lite")
        self.model_pool: List[str] = api_cfg.get(
            "active_model_pool",
            [
                "models/gemini-3.1-flash-lite",
                "models/gemini-3.5-flash-lite",
                "models/gemini-flash-lite-latest",
            ],
        )
        self.env_var = api_cfg.get("api_key_env_var", "GEMINI_API_KEY")
        self.temperature = float(api_cfg.get("temperature", 0.1))
        self.max_output_tokens = int(api_cfg.get("max_output_tokens_per_batch", 16384))
        self.batch_size = int(api_cfg.get("articles_per_api_batch", 60))
        self.retry_batch_size = int(api_cfg.get("retry_batch_size", 25))
        self.parallel_workers = int(api_cfg.get("parallel_workers", 10))
        self.rate_delay = float(api_cfg.get("rate_limit_delay_sec", 0.2))
        self.timeout_sec = int(api_cfg.get("request_timeout_sec", 75))
        self.max_retries = int(api_cfg.get("max_retries", 8))
        self. backoff_base = float(api_cfg.get("retry_backoff_base_sec", 2.0))

        self.max_sentences = int(rules_cfg.get("max_sentences", 5))
        self.max_input_chars = int(rules_cfg.get("max_input_content_chars", 520))

        self.logger = logging.getLogger("summarization_pipeline")
        self.api_keys = self._load_api_keys()
        self.api_key = self.api_keys[0] if self.api_keys else ""

        self._lock = threading.Lock()
        self._slot_counter = 0

        self.stats: Dict[str, Any] = {
            "llm_provider": self.provider,
            "active_models_used": self.model_pool,
            "api_keys_loaded_count": len(self.api_keys),
            "api_batches_attempted": 0,
            "api_batches_succeeded": 0,
            "api_batches_retried": 0,
            "api_batches_failed": 0,
            "articles_summarized_via_llm_api": 0,
            "articles_summarized_via_extractive_engine": 0,
            "total_articles_summarized": 0,
            "summarization_method": "100% Pure Google Gemini LLM API (Single-Method Multi-Key Batch Summarization)",
        }

    def _load_api_keys(self) -> List[str]:
        """Loads comma-separated Gemini API keys from GEMINI_API_KEY env var or Windows User Registry."""
        raw = os.environ.get(self.env_var, "").strip()
        if not raw and os.name == "nt":
            try:
                import winreg

                with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Environment") as reg_key:
                    val, _ = winreg.QueryValueEx(reg_key, self.env_var)
                    raw = str(val).strip()
            except Exception:
                pass
        return [k.strip() for k in raw.split(",") if k.strip()]

    def _next_key_and_model(self) -> Tuple[str, str]:
        with self._lock:
            idx = self._slot_counter
            self._slot_counter += 1
        if not self.api_keys:
            raise RuntimeError(
                f"No Gemini API keys found in environment variable '{self.env_var}'."
            )
        key = self.api_keys[idx % len(self.api_keys)]
        model = self.model_pool[(idx // len(self.api_keys)) % len(self.model_pool)]
        return key, model

    def _prepare_article_snippet(self, rec: Dict[str, Any]) -> str:
        title = str(rec.get("Title", "") or "").strip().replace("\n", " ").replace("|", " ")
        desc = str(rec.get("Description", "") or "").strip().replace("\n", " ").replace("|", " ")
        content = str(rec.get("Content", "") or "").strip().replace("\n", " ").replace("|", " ")

        if desc and desc.lower() not in content[:300].lower():
            combined_body = f"{desc}. {content}"
        else:
            combined_body = content

        combined_body = re.sub(r"\s+", " ", combined_body).strip()[: self.max_input_chars]
        return f"{title} :: {combined_body}"

    def _build_batch_prompt(self, records_slice: List[Dict[str, Any]]) -> str:
        n = len(records_slice)
        header = (
            f"You are an objective news summarization assistant. Summarize each of the following {n} news articles "
            f"(IDs 0 to {n - 1}) into a concise, factual summary of 3 to 4 sentences (strictly no more than 5 sentences). "
            "Preserve key entities, main events, and core context without adding external opinions. "
            "Output strictly ONE line per article in the exact format:\n"
            "ID|Summary text here\n"
            f"Do not skip any ID from 0 to {n - 1}, and do not put line breaks inside a summary.\n"
        )
        lines = [header]
        for local_id, rec in enumerate(records_slice):
            snippet = self._prepare_article_snippet(rec)
            lines.append(f"{local_id}|{snippet}")
        return "\n".join(lines)

    @staticmethod
    def _parse_batch_output(raw_text: str, expected_count: int) -> Dict[int, str]:
        """Parses pipe-delimited `ID|Summary` lines (with support for wrapped lines and numbered fallbacks)."""
        if not raw_text:
            return {}

        parsed: Dict[int, str] = {}
        current_id: Optional[int] = None
        line_pattern = re.compile(r"^\s*(?:article\s*|id\s*)?\[?(\d{1,3})\]?\s*(?:\||::|\:|\-|\.)\s*(.+)$", re.IGNORECASE)

        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("```"):
                continue
            m = line_pattern.match(line)
            if m:
                idx = int(m.group(1))
                text_part = m.group(2).strip()
                if 0 <= idx < expected_count and text_part:
                    current_id = idx
                    parsed[idx] = text_part
                    continue
            # Continuation of previous summary line
            if current_id is not None and current_id in parsed:
                parsed[current_id] = f"{parsed[current_id]} {line}".strip()

        return parsed

    def summarize_batch_via_api(
        self, records_slice: List[Dict[str, Any]]
    ) -> Dict[str, Tuple[str, int]]:
        """
        Sends a batch of records to the Google Gemini API and returns a mapping:
          article_id -> (validated_summary, sentence_count)
        """
        if not records_slice:
            return {}

        prompt = self._build_batch_prompt(records_slice)
        expected_n = len(records_slice)
        best_partial: Dict[str, Tuple[str, int]] = {}

        for attempt in range(self.max_retries):
            key, model = self._next_key_and_model()
            url = f"{self.endpoint}/{model}:generateContent?key={key}"
            payload = {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "temperature": self.temperature,
                    "maxOutputTokens": self.max_output_tokens,
                },
            }

            with self._lock:
                self.stats["api_batches_attempted"] += 1
                if attempt > 0:
                    self.stats["api_batches_retried"] += 1

            try:
                resp = requests.post(url, json=payload, timeout=self.timeout_sec)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        raw_text = "\n".join(p.get("text", "") for p in parts if p.get("text"))
                        parsed_local = self._parse_batch_output(raw_text, expected_n)

                        for local_id, raw_sum in parsed_local.items():
                            val_sum, s_cnt = enforce_five_sentence_limit(
                                raw_sum, max_sentences=self.max_sentences
                            )
                            if val_sum and len(val_sum) >= 35 and 1 <= s_cnt <= self.max_sentences:
                                art_id = str(records_slice[local_id]["article_id"])
                                best_partial[art_id] = (val_sum, s_cnt)

                        # Consider batch succeeded if we got at least 80% of items (any missing ones are caught by Pass 2/3)
                        if len(best_partial) >= max(1, int(expected_n * 0.80)):
                            with self._lock:
                                self.stats["api_batches_succeeded"] += 1
                            if self.rate_delay > 0:
                                time.sleep(self.rate_delay)
                            return best_partial
                elif resp.status_code in (429, 500, 502, 503, 504):
                    wait_s = min(12.0, self.backoff_base * (1.4 ** attempt))
                    time.sleep(wait_s)
                else:
                    time.sleep(1.0)
            except Exception:
                wait_s = min(10.0, self.backoff_base * (1.3 ** attempt))
                time.sleep(wait_s)

        if best_partial:
            with self._lock:
                self.stats["api_batches_succeeded"] += 1
            return best_partial

        with self._lock:
            self.stats["api_batches_failed"] += 1
        return {}

    def summarize_all_records_via_gemini(
        self,
        records: List[Dict[str, Any]],
        checkpoint_path: Optional[Path] = None,
    ) -> Tuple[List[str], List[int]]:
        """
        Summarizes 100% of `records` via parallel Google Gemini API batch calls with multi-pass
        missing-article retries and incremental checkpointing.
        """
        total = len(records)
        id_to_index: Dict[str, int] = {str(r["article_id"]): i for i, r in enumerate(records)}
        summaries: List[str] = [""] * total
        sentence_counts: List[int] = [0] * total

        # Load checkpoint if resuming an interrupted run
        if checkpoint_path and checkpoint_path.exists():
            try:
                with open(checkpoint_path, "r", encoding="utf-8") as cf:
                    ckpt_data = json.load(cf)
                restored = 0
                for art_id, pair in ckpt_data.get("summaries", {}).items():
                    idx = id_to_index.get(art_id)
                    if idx is not None and isinstance(pair, list) and len(pair) == 2 and pair[0]:
                        summaries[idx] = pair[0]
                        sentence_counts[idx] = int(pair[1])
                        restored += 1
                if restored > 0:
                    self.logger.info(
                        f"Restored {restored:,} / {total:,} already-completed Gemini API summaries from checkpoint."
                    )
            except Exception as exc:
                self.logger.warning(f"Could not read checkpoint ({exc}); starting fresh.")

        # Multi-pass schedule: Pass 1 (60/batch), Pass 2 (25/batch), Pass 3 (10/batch), Pass 4 (3/batch), Pass 5 (1/batch)
        pass_configs = [
            ("Pass 1 (Primary Parallel Batching)", self.batch_size),
            ("Pass 2 (Missing-Article Retry Batching)", self.retry_batch_size),
            ("Pass 3 (Fine Retry Batching)", 10),
            ("Pass 4 (Micro Retry Batching)", 3),
            ("Pass 5 (Single-Article Final Verification)", 1),
        ]

        for pass_name, cur_batch_size in pass_configs:
            pending_indices = [i for i in range(total) if not summaries[i] or sentence_counts[i] <= 0]
            if not pending_indices:
                break

            batches: List[List[Dict[str, Any]]] = []
            for start in range(0, len(pending_indices), cur_batch_size):
                slice_indices = pending_indices[start : start + cur_batch_size]
                batches.append([records[i] for i in slice_indices])

            self.logger.info(
                f"[Gemini API {pass_name}] Summarizing {len(pending_indices):,} remaining articles "
                f"in {len(batches):,} batches (batch_size={cur_batch_size}, workers={self.parallel_workers})..."
            )

            completed_batches = 0
            t_pass = time.time()

            with ThreadPoolExecutor(max_workers=self.parallel_workers) as executor:
                future_to_batch = {
                    executor.submit(self.summarize_batch_via_api, b): b for b in batches
                }
                for fut in as_completed(future_to_batch):
                    completed_batches += 1
                    res_map = fut.result()
                    if res_map:
                        for art_id, (val_sum, s_cnt) in res_map.items():
                            idx = id_to_index.get(art_id)
                            if idx is not None and not summaries[idx]:
                                summaries[idx] = val_sum
                                sentence_counts[idx] = s_cnt

                    if completed_batches % 25 == 0 or completed_batches == len(batches):
                        done_count = sum(1 for s in summaries if s)
                        pct = round((done_count / max(total, 1)) * 100.0, 2)
                        elapsed = round(time.time() - t_pass, 1)
                        self.logger.info(
                            f"  -> [{pass_name}] Batch {completed_batches:,}/{len(batches):,} | "
                            f"Total Summarized via Gemini API: {done_count:,}/{total:,} ({pct}%) | "
                            f"Elapsed: {elapsed}s"
                        )

                    if checkpoint_path and (completed_batches % 25 == 0 or completed_batches == len(batches)):
                        self._save_checkpoint(checkpoint_path, records, summaries, sentence_counts)
                        fresh_keys = self._load_api_keys()
                        if len(fresh_keys) > len(self.api_keys):
                            with self._lock:
                                self.api_keys = fresh_keys
                                self.stats["api_keys_loaded_count"] = len(fresh_keys)
                            self.logger.info(f"Dynamically loaded {len(fresh_keys)} Gemini API keys from environment!")

        done_total = sum(1 for s in summaries if s)
        self.stats["articles_summarized_via_llm_api"] = done_total
        self.stats["articles_summarized_via_extractive_engine"] = 0
        self.stats["total_articles_summarized"] = done_total

        if done_total < total:
            missing_n = total - done_total
            raise RuntimeError(
                f"Pure Gemini API Summarization incomplete: {missing_n} articles still unsummarized."
            )

        return summaries, sentence_counts

    def _save_checkpoint(
        self,
        checkpoint_path: Path,
        records: List[Dict[str, Any]],
        summaries: List[str],
        sentence_counts: List[int],
    ) -> None:
        try:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "summaries": {
                    str(records[i]["article_id"]): [summaries[i], int(sentence_counts[i])]
                    for i in range(len(records))
                    if summaries[i]
                }
            }
            tmp_path = checkpoint_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False)
            tmp_path.replace(checkpoint_path)
        except Exception as exc:
            self.logger.warning(f"Checkpoint save warning: {exc}")


# Backward-compatible alias
MistralSummarizerClient = GeminiBatchSummarizerClient
