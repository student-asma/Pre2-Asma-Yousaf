"""
Main Entry Point for Step 1: Data Scraping (Scraping/main.py)
Self-contained orchestrator that reads Scraping/config.json and produces:
  - Scraper_Data/scrapped_data.csv
  - Scraper_Data/summary.json
"""

import argparse
import csv
import json
import logging
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Scraping.feeds import FeedCollector
from Scraping.request_scraper import ArticleScraper
from Scraping.selenium_scraper import BrowserAutomationScraper
from Scraping.utils import ArticleValidator, load_scraping_config

CSV_COLUMNS = [
    "article_id",
    "Title",
    "Source",
    "Origin",
    "Content",
    "Time",
    "Author",
    "Description",
    "timezone",
    "feed_category",
    "word_count",
]


class NewsScrapingPipeline:
    """Self-contained Step 1 Data Scraping Pipeline."""

    def __init__(self, config_path: Optional[str] = None):
        self.config = load_scraping_config(config_path)
        self.base_dir = PROJECT_ROOT
        self.output_csv = self.base_dir / self.config["output_paths"]["scrapped_data_csv"]
        self.summary_json = self.base_dir / self.config["output_paths"]["summary_json"]
        self.output_csv.parent.mkdir(parents=True, exist_ok=True)

        self.logger = logging.getLogger("scraping_pipeline")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            ch = logging.StreamHandler()
            ch.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
            self.logger.addHandler(ch)

        self.seen_urls: Set[str] = set()
        self.seen_titles: Set[str] = set()
        self.completed_feeds: Set[str] = set()
        self.category_counts: Counter = Counter()
        self.source_counts: Counter = Counter()

        self._sync_existing_csv()

        self.validator = ArticleValidator(self.config, self.seen_urls, self.seen_titles)
        self.collector = FeedCollector(self.config, self.seen_urls)
        self.request_scraper = ArticleScraper(self.config)
        self.browser_scraper = BrowserAutomationScraper(self.config)

    def _sync_existing_csv(self) -> None:
        if not self.output_csv.exists():
            return
        try:
            df = pd.read_csv(self.output_csv, usecols=["Origin", "Title", "feed_category", "Source"])
            for url in df["Origin"].dropna().astype(str):
                self.seen_urls.add(url.strip())
            for title in df["Title"].dropna().astype(str):
                self.seen_titles.add(re.sub(r"[^a-z0-9]", "", title.lower()))
            for cat, cnt in df["feed_category"].value_counts().items():
                self.category_counts[str(cat)] = int(cnt)
            for src, cnt in df["Source"].value_counts().items():
                self.source_counts[str(src)] = int(cnt)
            self.logger.info(f"Loaded existing dataset: {len(df)} articles.")
        except Exception as exc:
            self.logger.warning(f"Could not sync existing CSV: {exc}")

    def _save_batch(self, records: List[Dict[str, Any]]) -> None:
        if not records:
            return
        file_exists = self.output_csv.exists() and self.output_csv.stat().st_size > 0
        with open(self.output_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            if not file_exists:
                writer.writeheader()
            writer.writerows(records)

    def update_summary_json(self) -> Dict[str, Any]:
        if not self.output_csv.exists():
            return {}
        df = pd.read_csv(self.output_csv)
        missing_fields = {col: int(df[col].isnull().sum()) for col in df.columns}
        sources_accessed = df["Source"].value_counts().to_dict()
        category_counts = df["feed_category"].value_counts().to_dict()

        summary_payload = {
            "stage": "Step 1: Data Scraping",
            "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "random_seed": self.config.get("random_seed", 42),
            "output_csv": str(self.output_csv),
            "total_collected_articles": int(len(df)),
            "unique_origins_urls": int(df["Origin"].nunique()),
            "unique_article_ids": int(df["article_id"].nunique()),
            "total_distinct_sources_accessed": int(df["Source"].nunique()),
            "category_distribution": {str(k): int(v) for k, v in category_counts.items()},
            "sources_accessed_counts": {str(k): int(v) for k, v in sources_accessed.items()},
            "missing_fields_count": missing_fields,
            "scraping_statistics": {
                "average_title_length_chars": round(float(df["Title"].astype(str).str.len().mean()), 1),
                "average_description_length_chars": round(float(df["Description"].astype(str).str.len().mean()), 1),
                "average_content_length_chars": round(float(df["Content"].astype(str).str.len().mean()), 1),
                "average_word_count": round(float(df["word_count"].mean()), 1),
                "validation_rejections_during_scraping": dict(self.validator.rejection_counts),
            },
        }
        with open(self.summary_json, "w", encoding="utf-8") as sf:
            json.dump(summary_payload, sf, indent=2, ensure_ascii=False)
        return summary_payload

    def run(self, target_per_category_override: Optional[int] = None) -> Dict[str, Any]:
        categories = list(self.config.get("categories", {}).keys())
        default_per_cat = self.config.get("target_per_category", 11000)
        batch_save_size = self.config.get("batch_save_size", 100)
        max_workers = self.config.get("scraper_settings", {}).get("max_workers", 32)
        wave_step = self.config.get("scraper_settings", {}).get("round_robin_wave_step", 250)

        final_targets = {cat: (target_per_category_override or default_per_cat) for cat in categories}
        cat_generators = {
            cat: self.collector.stream_category_candidates(cat, self.completed_feeds)
            for cat in categories
        }
        cat_exhausted = {cat: False for cat in categories}
        max_target = max(final_targets.values()) if final_targets else default_per_cat
        current_wave_cap = min(wave_step, max_target)

        while True:
            all_done = True
            for category_name in categories:
                final_t = final_targets[category_name]
                if self.category_counts[category_name] < final_t and not cat_exhausted[category_name]:
                    all_done = False

                wave_target = min(current_wave_cap, final_t)
                if self.category_counts[category_name] >= wave_target or cat_exhausted[category_name]:
                    continue

                pending_batch: List[Dict[str, Any]] = []
                gen = cat_generators[category_name]

                while self.category_counts[category_name] < wave_target:
                    try:
                        candidate_batch = next(gen)
                    except StopIteration:
                        cat_exhausted[category_name] = True
                        break

                    fresh = [item for item in candidate_batch if item.get("url") and item["url"] not in self.seen_urls]
                    if not fresh:
                        continue

                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        future_to_item = {executor.submit(self.request_scraper.scrape_article, item): item for item in fresh}
                        for future in as_completed(future_to_item):
                            if self.category_counts[category_name] >= wave_target:
                                for pf in future_to_item:
                                    pf.cancel()
                                break
                            try:
                                raw_article = future.result()
                            except Exception:
                                continue

                            is_valid, cleaned_record, _ = self.validator.validate_and_clean(raw_article)
                            if is_valid and cleaned_record:
                                self.seen_urls.add(cleaned_record["Origin"])
                                self.seen_titles.add(re.sub(r"[^a-z0-9]", "", cleaned_record["Title"].lower()))
                                pending_batch.append(cleaned_record)
                                self.category_counts[category_name] += 1
                                if len(pending_batch) >= batch_save_size:
                                    self._save_batch(pending_batch)
                                    pending_batch.clear()
                                    self.logger.info(
                                        f"Progress | {category_name}: {self.category_counts[category_name]}/{final_t} "
                                        f"| Total Saved: {sum(self.category_counts.values())} "
                                        f"| Balance: {dict(self.category_counts)}"
                                    )

                if pending_batch:
                    self._save_batch(pending_batch)
                    pending_batch.clear()

                self.logger.info(
                    f"[{category_name}] Wave Pass Done -> {self.category_counts[category_name]}/{final_t} "
                    f"| Total Dataset: {sum(self.category_counts.values())}"
                )

            if all_done or all(self.category_counts[c] >= final_targets[c] or cat_exhausted[c] for c in categories):
                break
            current_wave_cap = min(current_wave_cap + wave_step, max_target)

        return self.update_summary_json()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 1: Automated Multi-Source News Scraping Pipeline")
    parser.add_argument("--config", type=str, default=None, help="Path to Scraping/config.json")
    parser.add_argument("--target-per-category", type=int, default=None, help="Optional target override per category")
    args = parser.parse_args()

    pipeline = NewsScrapingPipeline(config_path=args.config)
    summary = pipeline.run(target_per_category_override=args.target_per_category)
    print(f"Total Validated Articles in Scraper_Data/scrapped_data.csv: {summary.get('total_collected_articles', 0)}")


if __name__ == "__main__":
    main()
