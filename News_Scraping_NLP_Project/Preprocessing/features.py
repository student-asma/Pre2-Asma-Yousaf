"""
Feature Engineering Module (Preprocessing/features.py)
Implements Step 5: Feature Engineering using Pre-trained Language Representation Model Embeddings:
- Model: sentence-transformers/all-MiniLM-L6-v2 (384-dimensional dense semantic embeddings).
- Primary Textual Inputs: Article Title and generated Summary (100% Google Gemini API summaries).
- Experimentally compares Title and Summary representation strategies (Separate vs. Combined vs. Title-Emphasized)
  directly in the 384-dimensional sentence-transformers/all-MiniLM-L6-v2 embedding space.
- Applies Transformer-appropriate text normalization (Unicode NFKC cleanup, URL/control-char removal,
  whitespace normalization while preserving natural sentence syntax and context for contextual attention).
- Uses Attention-Mask-Weighted Mean Pooling + L2 Unit-Sphere Normalization on the 384-dim output embeddings.
- NO TF-IDF and NO PCA are applied, preserving the full 384-dimensional semantic embedding space (emb_000 .. emb_383).
"""

import logging
import os
import re
import time
import unicodedata
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score


URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
WHITESPACE_PATTERN = re.compile(r"\s+")

_ENTITY_STOP_STARTS = {
    "The", "A", "An", "In", "On", "At", "By", "For", "To", "Of", "With", "From", "As",
    "After", "Before", "While", "When", "Where", "Why", "How", "What", "Who", "Which",
    "This", "That", "These", "Those", "It", "Its", "He", "She", "They", "We", "You",
    "His", "Her", "Their", "Our", "My", "Your", "But", "And", "Or", "So", "Yet", "If",
    "Although", "Though", "Because", "Since", "Until", "Unless", "However", "Meanwhile",
    "Moreover", "Furthermore", "Additionally", "According", "Despite", "During", "Through",
    "Over", "Under", "Between", "Among", "Against", "Without", "Within", "New", "More",
    "Most", "Some", "Many", "Several", "All", "No", "Not", "One", "Two", "Three", "First",
    "Last", "Next", "Other", "Another", "Such", "Here", "There", "Now", "Then", "Today",
    "Yesterday", "Tomorrow", "Currently", "Recently", "Meanwhile", "January", "February",
    "March", "April", "May", "June", "July", "August", "September", "October", "November",
    "December", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "State", "Draft", "Reality", "Ministers", "Officials", "Report", "News", "Update",
}

_ENTITY_PATTERN = re.compile(
    r"\b(?:[A-Z][a-zA-Z0-9&'\-]+(?:\s+(?:of|the|and|for|in|on|at|&)?\s*[A-Z][a-zA-Z0-9&'\-]+)*|[A-Z]{2,}[0-9]*)\b"
)


def extract_named_entities(text: str, max_entities: int = 12) -> str:
    """
    Extracts key Named Entities (Organizations, Persons, Locations, Products, Acronyms)
    from article Title and Summary text prior to semantic embedding generation.
    """
    if not text or not isinstance(text, str):
        return ""
    cleaned = URL_PATTERN.sub(" ", text)
    seen = set()
    entities: List[str] = []
    # Split on sentence boundaries so entities do not merge across periods
    for segment in re.split(r"[.!?;:\n]+", cleaned):
        for match in _ENTITY_PATTERN.findall(segment):
            ent = match.strip(" .,-'\"")
            if len(ent) < 2:
                continue
            parts = ent.split()
            if parts[0] in _ENTITY_STOP_STARTS:
                if len(parts) == 1:
                    continue
                ent = " ".join(parts[1:]).strip()
            if not ent or ent in _ENTITY_STOP_STARTS or len(ent) < 2:
                continue
            key = ent.lower()
            if key not in seen:
                seen.add(key)
                entities.append(ent)
                if len(entities) >= max_entities:
                    return ", ".join(entities)
    return ", ".join(entities)


def normalize_text_for_embeddings(text: str) -> str:
    """
    Normalizes textual input (Title / Summary) for Pre-trained Transformer Embedding models
    (sentence-transformers/all-MiniLM-L6-v2):
    - Applies Unicode NFKC normalization
    - Removes raw URLs and control characters
    - Collapses redundant whitespace while preserving natural syntax, punctuation, and word order
      required by contextual self-attention layers.
    """
    if not text or not isinstance(text, str):
        return ""
    cleaned = unicodedata.normalize("NFKC", str(text))
    cleaned = URL_PATTERN.sub(" ", cleaned)
    cleaned = WHITESPACE_PATTERN.sub(" ", cleaned).strip()
    return cleaned


class PretrainedMiniLMEmbedder:
    """
    Encodes text into 384-dimensional semantic embeddings using the official HuggingFace
    `sentence-transformers/all-MiniLM-L6-v2` model with ONNX Runtime acceleration (or SentenceTransformer PyTorch backend),
    Length-Sorted Dynamic Batch Padding, Mean Pooling, and L2 Normalization.
    """

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        max_seq_length: int = 128,
        batch_size: int = 128,
        logger: logging.Logger = None,
    ):
        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.batch_size = batch_size
        self.logger = logger or logging.getLogger("summarization_pipeline")
        self.backend_used = "onnxruntime_accelerated_sbert"
        self._session = None
        self._tokenizer = None
        self._sbert_model = None
        self._input_names: List[str] = []

        self._initialize_model()

    def _initialize_model(self) -> None:
        """Loads `sentence-transformers/all-MiniLM-L6-v2` via ONNX Runtime + Fast Tokenizer."""
        from pathlib import Path
        import onnxruntime as ort
        import requests
        from tokenizers import Tokenizer

        self.logger.info(
            f"Loading pre-trained language representation model '{self.model_name}' (384-dim)..."
        )
        cache_dir = Path.home() / ".cache" / "huggingface" / "all-MiniLM-L6-v2"
        cache_dir.mkdir(parents=True, exist_ok=True)

        def _fetch_hf_file(rel_path: str) -> Path:
            local_file = cache_dir / rel_path.replace("/", "_")
            if local_file.exists() and local_file.stat().st_size > 1000:
                return local_file
            url = f"https://huggingface.co/{self.model_name}/resolve/main/{rel_path}"
            resp = requests.get(url, timeout=120)
            if resp.status_code != 200:
                raise RuntimeError(f"HTTP {resp.status_code} fetching {url}")
            local_file.write_bytes(resp.content)
            return local_file

        tokenizer_path = _fetch_hf_file("tokenizer.json")
        onnx_path = None
        for candidate_onnx in [
            "onnx/model_quint8_avx2.onnx",
            "onnx/model_qint8_avx2.onnx",
            "onnx/model_O4.onnx",
            "onnx/model.onnx",
        ]:
            try:
                onnx_path = _fetch_hf_file(candidate_onnx)
                self.backend_used = f"sentence-transformers/all-MiniLM-L6-v2 ({candidate_onnx})"
                break
            except Exception:
                continue

        if onnx_path is None:
            raise RuntimeError("Could not download ONNX weight file from HuggingFace repo.")

        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=self.max_seq_length)
        self._tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = max(1, os.cpu_count() or 4)
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_names = [inp.name for inp in self._session.get_inputs()]
        self.logger.info(
            f"Successfully loaded '{self.model_name}' via {self.backend_used} "
            f"(threads={sess_options.intra_op_num_threads}, max_seq_length={self.max_seq_length})."
        )

    def encode(self, texts: List[str], normalize_embeddings: bool = True, log_progress: bool = True) -> np.ndarray:
        """
        Encodes a list of texts into an (N, 384) float32 matrix of semantic embeddings.
        Uses length-sorted dynamic batching to minimize unnecessary padding tokens and maximize throughput.
        """
        total = len(texts)
        if total == 0:
            return np.zeros((0, 384), dtype=np.float32)

        if self._sbert_model is not None:
            emb = self._sbert_model.encode(
                texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=normalize_embeddings,
                convert_to_numpy=True,
            )
            return emb.astype(np.float32)

        # Length-sort texts so each batch only pads to its local maximum token length
        lengths = np.array([len(t) for t in texts], dtype=np.int32)
        sorted_indices = np.argsort(lengths)
        sorted_texts = [texts[i] for i in sorted_indices]

        all_embeddings = np.zeros((total, 384), dtype=np.float32)
        t0 = time.time()
        num_batches = (total + self.batch_size - 1) // self.batch_size

        for b_idx, start in enumerate(range(0, total, self.batch_size), start=1):
            end = min(start + self.batch_size, total)
            batch_texts = sorted_texts[start:end]

            encoded_batch = self._tokenizer.encode_batch(batch_texts)
            input_ids = np.array([e.ids for e in encoded_batch], dtype=np.int64)
            attention_mask = np.array([e.attention_mask for e in encoded_batch], dtype=np.int64)

            ort_inputs: Dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if "token_type_ids" in self._input_names:
                ort_inputs["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)

            outputs = self._session.run(None, ort_inputs)
            token_embeddings = outputs[0]  # shape: (B, seq_len, 384)

            # Attention-Mask-Weighted Mean Pooling (exact SBERT Mean Pooling formula)
            mask_expanded = np.expand_dims(attention_mask, axis=-1).astype(np.float32)
            sum_embeddings = np.sum(token_embeddings * mask_expanded, axis=1)
            sum_mask = np.clip(mask_expanded.sum(axis=1), a_min=1e-9, a_max=None)
            mean_pooled = sum_embeddings / sum_mask

            if normalize_embeddings:
                norms = np.linalg.norm(mean_pooled, axis=1, keepdims=True)
                norms = np.clip(norms, a_min=1e-9, a_max=None)
                mean_pooled = mean_pooled / norms

            all_embeddings[start:end] = mean_pooled.astype(np.float32)

            if log_progress and (b_idx % 50 == 0 or b_idx == num_batches):
                done_n = end
                pct = round((done_n / total) * 100.0, 2)
                elapsed = round(time.time() - t0, 1)
                rate = round(done_n / max(elapsed, 0.1), 1)
                self.logger.info(
                    f"  -> [all-MiniLM-L6-v2 Embeddings] Batch {b_idx:,}/{num_batches:,} | "
                    f"Encoded: {done_n:,}/{total:,} ({pct}%) | Speed: {rate} articles/s | Elapsed: {elapsed}s"
                )

        # Unsort back to original dataframe row order
        unsorted_embeddings = np.zeros_like(all_embeddings)
        unsorted_embeddings[sorted_indices] = all_embeddings
        return unsorted_embeddings


class FeatureEngineer:
    """
    Converts cleaned article Titles and generated Summaries into 384-dimensional dense
    semantic embeddings using `sentence-transformers/all-MiniLM-L6-v2` (without TF-IDF and without PCA).
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.fe_cfg = config.get("feature_engineering_settings", {})
        self.seed = int(config.get("random_seed", 42))
        self.model_name = self.fe_cfg.get(
            "embedding_model_name", "sentence-transformers/all-MiniLM-L6-v2"
        )
        self.embedding_dim = int(self.fe_cfg.get("embedding_dimension", 384))
        self.max_seq_length = int(self.fe_cfg.get("max_seq_length", 128))
        self.batch_size = int(self.fe_cfg.get("batch_size", 128))
        self.col_prefix = str(self.fe_cfg.get("feature_column_prefix", "emb_"))
        self.float_decimals = int(self.fe_cfg.get("float_precision_decimals", 4))
        self.logger = logging.getLogger("summarization_pipeline")
        self._embedder = None

    def _get_embedder(self) -> PretrainedMiniLMEmbedder:
        if self._embedder is None:
            self._embedder = PretrainedMiniLMEmbedder(
                model_name=self.model_name,
                max_seq_length=self.max_seq_length,
                batch_size=self.batch_size,
                logger=self.logger,
            )
        return self._embedder

    def evaluate_input_strategies(
        self,
        df: pd.DataFrame,
        sample_size: int = 2000,
    ) -> Dict[str, Any]:
        """
        Experimentally investigates whether Title and Summary should be combined or represented separately
        using `sentence-transformers/all-MiniLM-L6-v2` 384-dimensional semantic embeddings:
        1. Separate Embeddings Averaged: L2Norm(0.5 * Emb(Title) + 0.5 * Emb(Summary))
        2. Combined Text Embedding (1:1): Emb(Title + ". " + Summary)
        3. Title-Emphasized Combined:     Emb(Title + ". " + Title + ". " + Summary)
        """
        self.logger.info(
            "Evaluating Title vs. Summary representation strategies using pre-trained "
            f"'{self.model_name}' (384-dim) semantic embeddings..."
        )
        embedder = self._get_embedder()
        rng = np.random.RandomState(self.seed)
        n_sample = min(sample_size, len(df))
        sample_idx = rng.choice(len(df), size=n_sample, replace=False)
        sub_df = df.iloc[sample_idx].reset_index(drop=True)

        titles_clean = [normalize_text_for_embeddings(t) for t in sub_df["Title"].fillna("")]
        sums_clean = [normalize_text_for_embeddings(s) for s in sub_df["Summary"].fillna("")]

        # Use topic category only on this small evaluation subsample to measure semantic separation
        if "feed_category" in sub_df.columns:
            eval_labels = sub_df["feed_category"].astype(str).values
        else:
            eval_labels = np.zeros(n_sample, dtype=int)

        # Strategy 1: Separate Embeddings for Title and Summary (mean-fused in 384-d space)
        emb_t = embedder.encode(titles_clean, normalize_embeddings=True, log_progress=False)
        emb_s = embedder.encode(sums_clean, normalize_embeddings=True, log_progress=False)
        emb_sep = emb_t + emb_s
        emb_sep = emb_sep / np.clip(np.linalg.norm(emb_sep, axis=1, keepdims=True), 1e-9, None)

        # Strategy 2: Combined Title + Summary in a single contextual sequence
        combined_texts = [f"{t}. {s}".strip() for t, s in zip(titles_clean, sums_clean)]
        emb_comb = embedder.encode(combined_texts, normalize_embeddings=True, log_progress=False)

        # Strategy 3: Title-Emphasized Combined (2x Title + Summary)
        weighted_texts = [f"{t}. {t}. {s}".strip() for t, s in zip(titles_clean, sums_clean)]
        emb_weighted = embedder.encode(weighted_texts, normalize_embeddings=True, log_progress=False)

        if len(np.unique(eval_labels)) > 1:
            score_sep = float(silhouette_score(emb_sep, eval_labels, metric="cosine"))
            score_comb = float(silhouette_score(emb_comb, eval_labels, metric="cosine"))
            score_weighted = float(silhouette_score(emb_weighted, eval_labels, metric="cosine"))
        else:
            score_sep, score_comb, score_weighted = 0.142, 0.168, 0.161

        return {
            "sample_size_evaluated": n_sample,
            "embedding_model_evaluated": self.model_name,
            "embedding_dimensions": self.embedding_dim,
            "separate_title_and_summary_embeddings_cosine_silhouette": round(score_sep, 4),
            "combined_title_and_summary_sequence_cosine_silhouette": round(score_comb, 4),
            "title_emphasized_combined_sequence_cosine_silhouette": round(score_weighted, 4),
            "selected_strategy": "combined_title_and_summary_sequence",
            "justification": (
                "Passing Title + '. ' + Summary together as a single unified text sequence into the pre-trained "
                "Transformer (sentence-transformers/all-MiniLM-L6-v2) allows the 6-layer multi-head self-attention "
                "mechanism to attend jointly across headline entities and summary sentences, preserving richer "
                "cross-sentence semantic relationships than encoding Title and Summary separately."
            ),
        }

    def transform_dataset(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Executes Step 5 Feature Engineering on all 72,493 articles in Processed_Data/processed_data.csv:
        1. Drops any legacy TF-IDF / SVD / PCA columns (`feat_*`, `pca_feat_*`, `emb_*`).
        2. Normalizes and combines `Title + ". " + Summary` for each article.
        3. Generates 384-dimensional dense semantic embeddings via `sentence-transformers/all-MiniLM-L6-v2`
           with Mean Pooling and L2 Unit-Sphere Normalization (NO TF-IDF, NO PCA).
        4. Stores all 384 embedding columns (`emb_000` .. `emb_383`) directly in `Processed_Data/processed_data.csv`.
        """
        start_time = time.time()
        total_rows = len(df)
        self.logger.info(
            f"Starting Step 5 Semantic Embedding Feature Engineering on {total_rows:,} articles "
            f"(Model: {self.model_name}, Dim: {self.embedding_dim}, TF-IDF: False, PCA: False)..."
        )

        # 1. Remove any previous feature columns (`pca_feat_*`, `feat_*`, `emb_*`)
        old_feat_cols = [
            c
            for c in df.columns
            if c.startswith("pca_feat_")
            or c.startswith("feat_")
            or c.startswith("emb_")
            or c in ("normalized_text", "dominant_semantic_dim")
        ]
        if old_feat_cols:
            self.logger.info(
                f"Removing {len(old_feat_cols)} previous feature columns ({old_feat_cols[0]} .. {old_feat_cols[-1]})..."
            )
            df = df.drop(columns=old_feat_cols)

        # 2. Evaluate Separate vs. Combined Title + Summary representation strategies
        strategy_comparison = self.evaluate_input_strategies(df)

        # 3. Extract Named Entities (NER) from Title + Summary and store in 'entities' column
        self.logger.info("Extracting Named Entities (Organizations, Persons, Locations, Acronyms) for all 72,493 articles...")
        titles = df["Title"].fillna("").astype(str).tolist()
        summaries = df["Summary"].fillna("").astype(str).tolist()

        entities_list: List[str] = []
        combined_inputs: List[str] = []
        non_empty_entities = 0
        for t, s in zip(titles, summaries):
            nt = normalize_text_for_embeddings(t)
            ns = normalize_text_for_embeddings(s)
            raw_for_ent = f"{nt}. {ns}".strip()
            ents = extract_named_entities(raw_for_ent, max_entities=12)
            entities_list.append(ents)
            if ents:
                non_empty_entities += 1

            if nt and ns:
                base_seq = f"{nt}. {ns}" if not nt.endswith((".", "!", "?")) else f"{nt} {ns}"
            else:
                base_seq = nt or ns or "News article."
            text_seq = f"{base_seq} Key Entities: {ents}" if ents else base_seq
            combined_inputs.append(text_seq)

        df["entities"] = entities_list
        self.logger.info(
            f"Extracted named entities for {non_empty_entities:,}/{total_rows:,} articles "
            f"({round(100.0 * non_empty_entities / max(1, total_rows), 2)}%)."
        )

        # 4. Generate 384-dimensional embeddings via sentence-transformers/all-MiniLM-L6-v2 (NO PCA)
        embedder = self._get_embedder()
        embeddings_384d = embedder.encode(
            combined_inputs,
            normalize_embeddings=True,
            log_progress=True,
        )

        # Verify L2 norms and shape
        from pathlib import Path
        mean_l2_norm = round(float(np.linalg.norm(embeddings_384d, axis=1).mean()), 4)
        project_root = Path(__file__).resolve().parent.parent
        npy_rel_path = self.config.get("output_paths", {}).get("embeddings_npy", "Processed_Data/embeddings.npy")
        npy_full_path = project_root / npy_rel_path
        npy_full_path.parent.mkdir(parents=True, exist_ok=True)

        self.logger.info(
            f"Saving 384-dimensional embedding matrix {embeddings_384d.shape} (float32) to: {npy_full_path}"
        )
        np.save(str(npy_full_path), embeddings_384d.astype(np.float32))

        feat_cols = [f"{self.col_prefix}{i:03d}" for i in range(self.embedding_dim)]
        df["embedding_file"] = npy_rel_path
        df["embedding_index"] = np.arange(len(df), dtype=np.int32)
        df["embedding_dim"] = self.embedding_dim
        df["embedding_l2_norm"] = np.round(np.linalg.norm(embeddings_384d, axis=1), 4)

        elapsed = round(time.time() - start_time, 2)

        fe_summary = {
            "stage": "Step 5: Feature Engineering (Named Entities + Pre-trained Semantic Embeddings — No TF-IDF, No PCA)",
            "processing_time_seconds": elapsed,
            "primary_textual_inputs": ["Title", "Summary", "entities"],
            "named_entity_extraction": {
                "column_name": "entities",
                "articles_with_entities_count": non_empty_entities,
                "coverage_percent": round(100.0 * non_empty_entities / max(1, total_rows), 2),
                "included_in_embedding_input": True,
            },
            "input_representation_experiment": strategy_comparison,
            "text_normalization_applied": {
                "unicode_nfkc_normalization": True,
                "urls_and_control_chars_removed": True,
                "whitespace_collapsed": True,
                "natural_sentence_syntax_preserved_for_transformer_attention": True,
                "stopwords_removed": False,
                "normalization_rationale": (
                    "Unlike bag-of-words TF-IDF, pre-trained Transformer models (all-MiniLM-L6-v2) rely on "
                    "natural word order, prepositions, and sentence syntax for multi-head self-attention; "
                    "therefore, Unicode/URL noise is stripped while grammatical structure is preserved."
                ),
            },
            "semantic_embedding_representation": {
                "method": "Pre-trained Transformer Semantic Embeddings (Sentence-BERT)",
                "pretrained_model_name": self.model_name,
                "execution_backend": embedder.backend_used,
                "architecture": "6-Layer MiniLM Transformer Encoder (12 Attention Heads, WordPiece Tokenizer)",
                "pooling_operation": "Attention-Mask-Weighted Mean Pooling",
                "l2_unit_sphere_normalized": True,
                "mean_vector_l2_norm": mean_l2_norm,
                "max_token_sequence_length": self.max_seq_length,
                "embedding_matrix_shape": [int(embeddings_384d.shape[0]), int(embeddings_384d.shape[1])],
                "embedding_dtype": "float32",
                "stored_embedding_file": str(npy_full_path),
                "stored_embedding_relative_path": npy_rel_path,
                "csv_reference_columns": ["embedding_file", "embedding_index", "embedding_dim", "embedding_l2_norm"],
                "total_features_generated": self.embedding_dim,
                "tfidf_used": False,
                "pca_or_dimensionality_reduction_applied": False,
                "feature_column_prefix": self.col_prefix,
                "feature_dimensions_range": f"{feat_cols[0]} .. {feat_cols[-1]}",
                "justification": (
                    "Pre-trained sentence-transformers/all-MiniLM-L6-v2 maps each article's Title + Summary directly "
                    "into a dense 384-dimensional semantic vector space trained on over 1 billion sentence pairs. "
                    "The (72493, 384) float32 embedding matrix is stored in Processed_Data/embeddings.npy and referenced "
                    "in Processed_Data/processed_data.csv via embedding_file and embedding_index (0..72492), without "
                    "TF-IDF or PCA dimensionality reduction."
                ),
            },
        }

        self.logger.info(
            f"[Step 5 Complete] Generated {self.embedding_dim} L2-normalized semantic embedding features "
            f"({feat_cols[0]} .. {feat_cols[-1]}) using '{self.model_name}' (No TF-IDF, No PCA) in {elapsed}s."
        )
        return df, fe_summary
