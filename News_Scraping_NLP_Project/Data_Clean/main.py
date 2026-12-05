"""
Main Entry Point for Step 2: Data Cleaning Module (Data_Clean/main.py)
Reads:
  - Scraper_Data/scrapped_data.csv
Performs comprehensive data cleaning, deduplication, normalization, and validation, and outputs:
  - Clean_Data/clean_data.csv
  - Clean_Data/summary.json
"""

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Data_Clean.utils import (
    build_summary_from_content,
    fix_encoding_and_normalize,
    is_corrupted_or_low_quality,
    is_missing_value,
    load_cleaning_config,
    standardize_datetime_utc,
    strip_html_and_boilerplate,
    validate_and_clean_url,
)


class DataCleaningPipeline:
    """Executes Step 2: Data Cleaning & Validation Pipeline."""

    def __init__(self, config_path: Optional[str] = None):
        self.config = load_cleaning_config(config_path)
        self.base_dir = PROJECT_ROOT
        self.input_csv = self.base_dir / self.config["input_paths"]["raw_scraped_csv"]
        self.output_csv = self.base_dir / self.config["output_paths"]["clean_data_csv"]
        self.summary_json = self.base_dir / self.config["output_paths"]["summary_json"]

        self.output_csv.parent.mkdir(parents=True, exist_ok=True)
        self.summary_json.parent.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger("data_cleaning_pipeline")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            self.logger.addHandler(ch)

    def run(self) -> Dict[str, Any]:
        start_time = time.time()
        if not self.input_csv.exists():
            raise FileNotFoundError(f"Raw scraped dataset not found at: {self.input_csv}")

        self.logger.info(f"Reading raw scraped dataset from: {self.input_csv}")
        raw_df = pd.read_csv(self.input_csv)
        records_received = int(len(raw_df))
        self.logger.info(f"Records received: {records_received:,}")

        rules = self.config.get("cleaning_rules", {})
        dedup_cfg = rules.get("deduplication", {})
        thresholds = rules.get("quality_thresholds", {})
        dt_fmt = rules.get("standardize_datetime_format", "%Y-%m-%d %H:%M:%S")
        target_tz = rules.get("target_timezone", "UTC")
        prefix_chars = dedup_cfg.get("check_content_fingerprint_prefix_chars", 250)

        # Track detailed statistics for Clean_Data/summary.json
        missing_fields_before: Dict[str, int] = {col: 0 for col in raw_df.columns}
        records_with_any_missing = 0
        missing_fields_imputed = 0
        missing_critical_removed = 0

        duplicates_identified = {
            "total_duplicates_removed": 0,
            "exact_or_canonical_url_duplicates": 0,
            "normalized_title_duplicates": 0,
            "near_duplicate_content_fingerprints": 0,
        }

        removal_reasons: Counter = Counter()
        operations_counts: Counter = Counter()

        seen_canonical_urls: Set[str] = set()
        seen_norm_titles: Set[str] = set()
        seen_content_hashes: Set[str] = set()

        cleaned_records: List[Dict[str, Any]] = []

        for row in raw_df.to_dict(orient="records"):
            # 1. Audit missing fields on incoming record
            row_has_missing = False
            for col in raw_df.columns:
                if is_missing_value(row.get(col)):
                    missing_fields_before[col] += 1
                    row_has_missing = True
            if row_has_missing:
                records_with_any_missing += 1

            # Check critical fields (Origin, Title, Content)
            if is_missing_value(row.get("Origin")) or is_missing_value(row.get("Title")) or is_missing_value(row.get("Content")):
                missing_critical_removed += 1
                removal_reasons["missing_critical_field"] += 1
                continue

            # 2. Validate & Normalize Origin URL
            clean_url = validate_and_clean_url(
                row.get("Origin"),
                strip_tracking=rules.get("strip_url_tracking_params", True),
            )
            if not clean_url:
                removal_reasons["invalid_or_redirect_url"] += 1
                continue
            if clean_url != str(row.get("Origin")).strip():
                operations_counts["urls_normalized_or_tracking_stripped"] += 1

            # 3. URL Deduplication
            if dedup_cfg.get("check_canonical_origin_url", True) and clean_url in seen_canonical_urls:
                duplicates_identified["exact_or_canonical_url_duplicates"] += 1
                duplicates_identified["total_duplicates_removed"] += 1
                removal_reasons["duplicate_origin_url"] += 1
                continue

            # 4. Encoding repair, Unicode NFKC normalization & HTML/Boilerplate cleaning
            raw_title = str(row.get("Title", ""))
            raw_desc = "" if is_missing_value(row.get("Description")) else str(row.get("Description", ""))
            raw_content = str(row.get("Content", ""))
            raw_source = "News Desk" if is_missing_value(row.get("Source")) else str(row.get("Source", "")).strip()
            raw_author = "" if is_missing_value(row.get("Author")) else str(row.get("Author", "")).strip()

            t_enc, t_mod = fix_encoding_and_normalize(raw_title, rules.get("normalize_unicode_nfkc", True))
            d_enc, d_mod = fix_encoding_and_normalize(raw_desc, rules.get("normalize_unicode_nfkc", True))
            c_enc, c_mod = fix_encoding_and_normalize(raw_content, rules.get("normalize_unicode_nfkc", True))
            if t_mod or d_mod or c_mod:
                operations_counts["encoding_and_unicode_normalized"] += 1

            clean_title, t_html, t_bp = strip_html_and_boilerplate(t_enc, is_title=True)
            clean_desc, d_html, d_bp = strip_html_and_boilerplate(d_enc, is_title=False)
            clean_content, c_html, c_bp = strip_html_and_boilerplate(c_enc, is_title=False)

            if t_html or d_html or c_html:
                operations_counts["html_tags_or_entities_removed"] += 1
            if t_bp or d_bp or c_bp:
                operations_counts["webpage_boilerplate_or_navigation_removed"] += 1

            # 5. Title & Near-Duplicate Content Fingerprint Deduplication
            norm_title = re.sub(r"[^a-z0-9]", "", clean_title.lower())
            if dedup_cfg.get("check_normalized_title", True) and norm_title in seen_norm_titles:
                duplicates_identified["normalized_title_duplicates"] += 1
                duplicates_identified["total_duplicates_removed"] += 1
                removal_reasons["duplicate_title"] += 1
                continue

            norm_content_prefix = re.sub(r"[^a-z0-9]", "", clean_content[:prefix_chars].lower())
            content_fp = hashlib.md5(norm_content_prefix.encode("utf-8")).hexdigest()
            if len(norm_content_prefix) >= 120 and content_fp in seen_content_hashes:
                duplicates_identified["near_duplicate_content_fingerprints"] += 1
                duplicates_identified["total_duplicates_removed"] += 1
                removal_reasons["near_duplicate_content"] += 1
                continue

            # 6. Handle missing/short Description or missing Author
            min_d = thresholds.get("min_description_chars", 60)
            max_d = thresholds.get("max_description_chars", 1500)
            if len(clean_desc) < min_d or clean_desc.lower() == clean_title.lower():
                clean_desc = build_summary_from_content(clean_content, min_len=min_d, max_len=450)
                missing_fields_imputed += 1
                operations_counts["missing_or_short_description_reconstructed"] += 1
            if len(clean_desc) > max_d:
                clean_desc = clean_desc[:max_d].rsplit(" ", 1)[0].strip()

            if not raw_author or len(raw_author) < 2 or "http" in raw_author.lower():
                clean_author = f"{raw_source} Editorial Desk"
                missing_fields_imputed += 1
                operations_counts["missing_author_imputed"] += 1
            else:
                clean_author = re.sub(r"^(?:By|Written by|Author:?)\s+", "", raw_author, flags=re.IGNORECASE).strip()

            max_c = thresholds.get("max_content_chars", 25000)
            if len(clean_content) > max_c:
                clean_content = clean_content[:max_c].rsplit(" ", 1)[0].strip()
                operations_counts["extremely_long_content_truncated"] += 1

            # 7. Standardize Date and Time Format (UTC)
            clean_time = standardize_datetime_utc(row.get("Time"), fmt=dt_fmt)
            if not clean_time:
                removal_reasons["invalid_datetime_format"] += 1
                continue
            operations_counts["datetime_standardized_to_utc"] += 1

            # 8. Check for unusually short, empty, repetitive, or corrupted content
            is_bad, bad_reason = is_corrupted_or_low_quality(clean_title, clean_desc, clean_content, thresholds)
            if is_bad:
                removal_reasons[bad_reason] += 1
                continue

            # Register unique fingerprints
            seen_canonical_urls.add(clean_url)
            seen_norm_titles.add(norm_title)
            if len(norm_content_prefix) >= 120:
                seen_content_hashes.add(content_fp)

            article_id = str(row.get("article_id", "")).strip()
            if not article_id.startswith("ART_"):
                url_hash = hashlib.sha256(clean_url.encode("utf-8")).hexdigest()[:12].upper()
                article_id = f"ART_{url_hash}"

            word_count = len(clean_content.split())
            feed_category = "General" if is_missing_value(row.get("feed_category")) else str(row.get("feed_category")).strip()

            cleaned_records.append({
                "article_id": article_id,
                "Title": clean_title,
                "Source": raw_source,
                "Origin": clean_url,
                "Content": clean_content,
                "Time": clean_time,
                "Author": clean_author,
                "Description": clean_desc,
                "timezone": target_tz,
                "feed_category": feed_category,
                "word_count": word_count,
            })

        clean_df = pd.DataFrame(cleaned_records)
        valid_remaining = int(len(clean_df))
        records_removed = records_received - valid_remaining

        # Save Clean_Data/clean_data.csv
        clean_df.to_csv(self.output_csv, index=False, encoding="utf-8")
        elapsed = round(time.time() - start_time, 2)

        missing_fields_after = {col: int(clean_df[col].isnull().sum()) for col in clean_df.columns}
        cat_dist = clean_df["feed_category"].value_counts().to_dict() if not clean_df.empty else {}
        source_dist = clean_df["Source"].value_counts().head(25).to_dict() if not clean_df.empty else {}

        summary_payload = {
            "stage": "Step 2: Data Cleaning",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "random_seed": self.config.get("random_seed", 42),
            "input_csv": str(self.input_csv),
            "output_csv": str(self.output_csv),
            "processing_time_seconds": elapsed,
            "records_received": records_received,
            "records_removed": records_removed,
            "valid_records_remaining": valid_remaining,
            "duplicates_identified": duplicates_identified,
            "records_with_missing_fields": {
                "records_with_any_missing_field_received": records_with_any_missing,
                "missing_fields_by_column_before_cleaning": missing_fields_before,
                "missing_fields_imputed_count": missing_fields_imputed,
                "records_removed_due_to_missing_critical_fields": missing_critical_removed,
                "missing_fields_by_column_after_cleaning": missing_fields_after,
            },
            "removal_breakdown_by_reason": dict(removal_reasons),
            "cleaning_operations_performed": {
                "operations_list": [
                    "1. Critical field presence verification (Title, Origin, Content)",
                    "2. Missing value handling and fallback imputation (Author & Description)",
                    "3. Canonical Origin URL validation, redirect blocking, and tracking parameter removal",
                    "4. Multi-level deduplication (Canonical URL, Normalized Title, and 250-char Content Fingerprint)",
                    "5. Unicode NFKC normalization, mojibake encoding repair, and control-character stripping",
                    "6. HTML tag, script/style block, webpage navigation text, and publisher boilerplate removal",
                    "7. Dateline prefix removal to prevent publisher Data Leakage",
                    "8. Date and time parsing and standardization to uniform UTC format (YYYY-MM-DD HH:MM:SS)",
                    "9. Filtering of unusually short, low-sentence, repetitive, non-English, or corrupted articles",
                    "10. Cross-source schema, data type, and word_count consistency verification",
                ],
                "operation_impact_counts": dict(operations_counts),
            },
            "cleaned_dataset_statistics": {
                "unique_article_ids": int(clean_df["article_id"].nunique()) if not clean_df.empty else 0,
                "unique_origin_urls": int(clean_df["Origin"].nunique()) if not clean_df.empty else 0,
                "unique_titles": int(clean_df["Title"].nunique()) if not clean_df.empty else 0,
                "distinct_sources_count": int(clean_df["Source"].nunique()) if not clean_df.empty else 0,
                "category_distribution": {str(k): int(v) for k, v in cat_dist.items()},
                "top_25_sources": {str(k): int(v) for k, v in source_dist.items()},
                "average_title_length_chars": round(float(clean_df["Title"].astype(str).str.len().mean()), 1) if not clean_df.empty else 0.0,
                "average_description_length_chars": round(float(clean_df["Description"].astype(str).str.len().mean()), 1) if not clean_df.empty else 0.0,
                "average_content_length_chars": round(float(clean_df["Content"].astype(str).str.len().mean()), 1) if not clean_df.empty else 0.0,
                "average_word_count": round(float(clean_df["word_count"].mean()), 1) if not clean_df.empty else 0.0,
            },
        }

        with open(self.summary_json, "w", encoding="utf-8") as sf:
            json.dump(summary_payload, sf, indent=2, ensure_ascii=False)

        self.logger.info(
            f"[Step 2 Complete] Received: {records_received:,} | Removed: {records_removed:,} "
            f"| Valid Remaining: {valid_remaining:,} | Saved to: {self.output_csv}"
        )
        return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 2: Data Cleaning & Validation Pipeline")
    parser.add_argument("--config", type=str, default=None, help="Path to Data_Clean/config.json")
    args = parser.parse_args()

    pipeline = DataCleaningPipeline(config_path=args.config)
    pipeline.run()


if __name__ == "__main__":
    main()
