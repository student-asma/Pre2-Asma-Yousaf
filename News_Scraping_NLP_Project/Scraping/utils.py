"""
Reusable Utilities, Text Sanitizer & Real-Time Validator (Scraping/utils.py)
Self-contained utility module for Step 1: Data Scraping.
"""

import hashlib
import html
import json
import os
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import numpy as np
import pandas as pd
from bs4 import BeautifulSoup
from dateutil import parser as date_parser

try:
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 42
    HAS_LANGDETECT = True
except ImportError:
    HAS_LANGDETECT = False


ENGLISH_STOPWORDS = {
    "the", "be", "to", "of", "and", "a", "in", "that", "have", "it",
    "for", "not", "on", "with", "he", "as", "you", "do", "at", "this",
    "but", "his", "by", "from", "they", "we", "say", "her", "she", "or",
    "an", "will", "my", "one", "all", "would", "there", "their", "what",
    "so", "up", "out", "if", "about", "who", "get", "which", "go", "me",
    "when", "make", "can", "like", "time", "no", "just", "him", "know",
    "take", "people", "into", "year", "your", "good", "some", "could",
    "them", "see", "other", "than", "then", "now", "look", "only", "come",
    "its", "over", "think", "also", "back", "after", "use", "two", "how",
    "our", "work", "first", "well", "way", "even", "new", "want", "because",
    "any", "these", "give", "day", "most", "us", "is", "are", "was", "were",
    "has", "had", "been", "said"
}

TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content",
    "at_medium", "at_campaign", "at_custom1", "at_custom2", "at_custom3", "at_custom4",
    "fbclid", "gclid", "msclkid", "ncid", "ocid", "cmpid", "ito", "rss", "ref",
    "source", "partner", "guccounter", "guce_referrer", "guce_referrer_sig"
}

REDIRECT_DOMAINS = {
    "feedproxy.google.com", "news.google.com", "www.bing.com", "bing.com",
    "t.co", "bit.ly", "tinyurl.com", "ow.ly", "buff.ly", "dlvr.it", "ift.tt"
}

BOILERPLATE_PATTERNS = [
    r"\s*,\s*external\b",
    r"The post .*? appeared first on .*?\.?$",
    r"appeared first on .*?\.?$",
    r"Continue reading.*$",
    r"Read more:.*$",
    r"Read More:.*$",
    r"READ MORE:.*$",
    r"Also [Rr]ead:.*$",
    r"Related [Aa]rticles?:.*$",
    r"Click here to .*?\.?$",
    r"Sign up (?:here|for) .*?(?:newsletter|stories).*?\.?$",
    r"Those outside the UK can sign up here\s*\.?",
    r"Have you been affected by (?:the )?(?:issues|problems) .*?\?",
    r"Do you claim .*?\?\s*Share your experience\.?",
    r"Subscribe to .*?\.?$",
    r"Follow us on (?:Twitter|X|Facebook|Instagram|WhatsApp|Telegram|LinkedIn).*?\.?$",
    r"Image source,\s*[^\n.]+",
    r"Image caption,\s*[^\n.]+",
    r"Media caption,\s*[^\n.]+",
    r"Photo:\s*[^\n.]+",
    r"Photograph:\s*[^\n.]+",
    r"Credit:\s*[^\n.]+",
    r"\((?:Photo|Image)\s+by\s+[^)]+\)",
    r"Copyright\s*(?:©|\(c\))?\s*\d{4}.*$",
    r"All rights reserved\.?.*$",
    r"Reference\s*(?:code|ID|No)?\s*[:#-]?\s*[A-Za-z0-9_-]{4,}.*$",
    r"Ref\s*[:#]\s*[A-Za-z0-9_-]{4,}.*$",
    r"Article\s*ID\s*[:#]?\s*[A-Za-z0-9_-]{4,}.*$",
    r"\[(?:…|\.\.\.|&#8230;|more)\]",
    r"https?://\S+",
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,7}\b",
]

DATELINE_PREFIX_REGEX = re.compile(
    r"^[A-Z\s,/.-]{2,35}\s*\((?:Reuters|AP|AFP|Bloomberg|BBC|Al Jazeera|CNN|Staff)\)\s*[-—–:]\s*",
    re.IGNORECASE,
)

JUNK_LINE_PATTERNS = re.compile(
    r"(?:^advertisement$|^sponsored$|^share this article|^copy link|^read more|"
    r"^sign up for|^subscribe to|^cookie policy|^privacy policy|^terms of service|"
    r"^getty images$|^reuters$|^afp$|^associated press$|^skip to content|"
    r"^listen to this article|^watch:|^\d+\s*min\s*read$|^published\s+\d+)",
    re.IGNORECASE,
)


def set_reproducible_seed(seed: int = 42) -> None:
    """Fix random state across Python and NumPy for reproducible execution."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_scraping_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load Scraping/config.json and fix random seed."""
    if config_path is None:
        config_path = str(Path(__file__).resolve().parent / "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    set_reproducible_seed(cfg.get("random_seed", 42))
    return cfg


class RobotsTxtManager:
    """
    Respects website access policies and robots.txt directives (Section 3 Step 1):
    1. Fetches and caches each domain's /robots.txt using urllib.robotparser.RobotFileParser.
    2. Verifies whether our User-Agent is allowed to fetch an article path (can_fetch).
    3. Extracts official 'Sitemap:' XML URLs declared inside /robots.txt.
    """

    def __init__(self, user_agent: str = "*"):
        self.user_agent = user_agent
        self._parsers: Dict[str, Optional[RobotFileParser]] = {}
        self._sitemaps: Dict[str, list] = {}

    def _load_domain_robots(self, origin: str, session: Any, timeout: int = 8) -> None:
        if origin in self._parsers:
            return
        robots_url = f"{origin.rstrip('/')}/robots.txt"
        rp = RobotFileParser()
        rp.set_url(robots_url)
        discovered_sitemaps = []
        try:
            resp = session.get(robots_url, timeout=timeout)
            if resp.status_code == 200 and resp.text:
                lines = resp.text.splitlines()
                rp.parse(lines)
                for line in lines:
                    if line.strip().lower().startswith("sitemap:"):
                        sm_url = line.split(":", 1)[1].strip()
                        if sm_url.startswith(("http://", "https://")):
                            discovered_sitemaps.append(sm_url)
                self._parsers[origin] = rp
            else:
                self._parsers[origin] = None
        except Exception:
            self._parsers[origin] = None
        self._sitemaps[origin] = discovered_sitemaps

    def is_allowed(self, url: str, session: Any) -> bool:
        """Check if robots.txt allows fetching the target URL."""
        try:
            parsed = urlparse(url)
            origin = f"{parsed.scheme}://{parsed.netloc}"
            self._load_domain_robots(origin, session)
            rp = self._parsers.get(origin)
            if rp is None:
                return True
            return rp.can_fetch(self.user_agent, url)
        except Exception:
            return True

    def get_robots_sitemaps(self, origin: str, session: Any) -> list:
        """Return official XML sitemap URLs declared in the domain's robots.txt."""
        self._load_domain_robots(origin, session)
        return list(self._sitemaps.get(origin, []))


class TextSanitizer:
    """Cleans raw HTML/RSS text into pure human-readable English sentences ('just text')."""

    @staticmethod
    def strip_html(raw_text: str) -> str:
        if not raw_text:
            return ""
        text = html.unescape(str(raw_text))
        if "<" in text and ">" in text:
            soup = BeautifulSoup(text, "html.parser")
            for tag in soup(["script", "style", "nav", "footer", "aside", "figure", "figcaption", "noscript", "form", "button"]):
                tag.decompose()
            text = soup.get_text(separator=" ")
        return html.unescape(text)

    @classmethod
    def clean_text(cls, raw_text: str, is_title: bool = False) -> str:
        text = cls.strip_html(raw_text)
        if not text:
            return ""
        if not is_title:
            text = DATELINE_PREFIX_REGEX.sub("", text)
        for pattern in BOILERPLATE_PATTERNS:
            text = re.sub(pattern, " ", text, flags=re.IGNORECASE | re.MULTILINE)
        if is_title:
            text = re.sub(
                r"\s+(?:[-|–—]\s*(?:BBC(?:\s+News|\s+Sport)?|Al\s+Jazeera|The\s+Guardian|TechCrunch|"
                r"CNBC|ESPN|NPR|Politico|The\s+Hill|ScienceDaily|Reuters|Dawn|The\s+Independent|"
                r"Wired|The\s+Verge|Ars\s+Technica|VentureBeat|CBS\s+Sports|Sky\s+Sports))\s*$",
                "",
                text,
                flags=re.IGNORECASE,
            )
        text = text.replace("Â£", "£").replace("Â ", " ").replace("Â", "")
        text = re.sub(r"\[[^\]]{0,35}\]", " ", text)
        text = re.sub(r"[\r\n\t]+", " ", text)
        text = re.sub(r"\s{2,}", " ", text).strip()
        return text.strip(" -–—|:;•*")

    @classmethod
    def clean_paragraphs(cls, paragraphs: list) -> str:
        cleaned_paras = []
        seen_paras = set()
        for p in paragraphs:
            text = cls.clean_text(p, is_title=False)
            if len(text) < 35 or JUNK_LINE_PATTERNS.search(text):
                continue
            alpha_count = sum(1 for c in text if c.isalpha())
            if alpha_count / max(len(text), 1) < 0.65:
                continue
            norm = text.lower()
            if norm not in seen_paras:
                seen_paras.add(norm)
                cleaned_paras.append(text)
        return " ".join(cleaned_paras)

    @classmethod
    def build_fallback_description(cls, content: str, min_len: int = 60, max_len: int = 450) -> str:
        if not content:
            return ""
        sentences = re.split(r"(?<=[.!?])\s+", content)
        summary_parts = []
        current_len = 0
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 20:
                continue
            if current_len + len(sent) + 1 > max_len and current_len >= min_len:
                break
            summary_parts.append(sent)
            current_len += len(sent) + 1
            if current_len >= 180 and len(summary_parts) >= 2:
                break
        summary = " ".join(summary_parts).strip()
        if len(summary) < min_len:
            summary = content[:max_len].rsplit(" ", 1)[0].strip()
        return summary


class ArticleValidator:
    """Validates scraped articles against config rules before saving to Scraper_Data/scrapped_data.csv."""

    def __init__(self, config: Dict[str, Any], seen_urls: Set[str], seen_titles: Set[str]):
        self.rules = config.get("validation_rules", {})
        self.scraper_cfg = config.get("scraper_settings", {})
        self.seen_urls = seen_urls
        self.seen_titles = seen_titles
        self.rejection_counts: Dict[str, int] = {
            "invalid_or_redirect_url": 0,
            "duplicate_url": 0,
            "duplicate_title": 0,
            "title_length_invalid": 0,
            "description_length_invalid": 0,
            "content_length_invalid": 0,
            "non_english_language": 0,
            "invalid_datetime": 0,
        }

    def normalize_url(self, url: str) -> Optional[str]:
        if not url or not isinstance(url, str):
            return None
        url = url.strip()
        if not url.startswith(("http://", "https://")):
            return None
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            if not domain or "." not in domain:
                return None
            if self.rules.get("disallow_redirects", True):
                for bad_domain in REDIRECT_DOMAINS:
                    if domain == bad_domain or domain.endswith("." + bad_domain):
                        return None
            if self.scraper_cfg.get("strip_tracking_params", True) and parsed.query:
                clean_query = [
                    (k, v)
                    for k, v in parse_qsl(parsed.query, keep_blank_values=False)
                    if k.lower() not in TRACKING_PARAMS and not k.lower().startswith(("utm_", "at_"))
                ]
                query_str = urlencode(clean_query)
            else:
                query_str = parsed.query
            clean_path = parsed.path.rstrip("/") if parsed.path != "/" else "/"
            return urlunparse((parsed.scheme.lower(), domain, clean_path, "", query_str, ""))
        except Exception:
            return None

    def is_english(self, title: str, text_sample: str) -> bool:
        combined = f"{title} {text_sample[:1000]}".strip()
        if not combined:
            return False
        min_ascii = self.rules.get("min_ascii_ratio", 0.92)
        non_space = [c for c in combined if not c.isspace()]
        if not non_space:
            return False
        if (sum(1 for c in non_space if ord(c) < 128) / len(non_space)) < min_ascii:
            return False
        words = re.findall(r"\b[a-zA-Z]+\b", combined.lower())
        if len(words) < 15:
            return False
        stopword_hits = sum(1 for w in words if w in ENGLISH_STOPWORDS)
        if stopword_hits < self.rules.get("min_english_stopwords", 3) or (stopword_hits / len(words)) < 0.08:
            return False
        if HAS_LANGDETECT:
            try:
                if detect(combined[:600]) != "en":
                    return False
            except Exception:
                pass
        return True

    def standardize_datetime(self, raw_date: Any) -> Tuple[str, str]:
        fmt = self.rules.get("datetime_format", "%Y-%m-%d %H:%M:%S")
        target_tz = self.rules.get("timezone", "UTC")
        dt_obj: Optional[datetime] = None
        if raw_date:
            if isinstance(raw_date, datetime):
                dt_obj = raw_date
            elif isinstance(raw_date, str):
                try:
                    dt_obj = date_parser.parse(raw_date.strip())
                except Exception:
                    dt_obj = None
        if dt_obj is None:
            dt_obj = datetime.now(timezone.utc)
        dt_utc = dt_obj.astimezone(timezone.utc) if dt_obj.tzinfo is not None else dt_obj.replace(tzinfo=timezone.utc)
        return dt_utc.strftime(fmt), target_tz

    @staticmethod
    def clean_author(raw_author: Any, source_name: str) -> str:
        if raw_author and isinstance(raw_author, str):
            author = TextSanitizer.clean_text(raw_author, is_title=True)
            author = re.sub(r"^(?:By|Written by|Author:?)\s+", "", author, flags=re.IGNORECASE).strip()
            if 2 <= len(author) <= 75 and "http" not in author.lower() and "@" not in author:
                return author
        return f"{source_name} Editorial Desk"

    @staticmethod
    def generate_article_id(canonical_url: str) -> str:
        url_hash = hashlib.sha256(canonical_url.encode("utf-8")).hexdigest()[:12].upper()
        return f"ART_{url_hash}"

    def validate_and_clean(self, raw_article: Dict[str, Any]) -> Tuple[bool, Optional[Dict[str, Any]], str]:
        clean_url = self.normalize_url(raw_article.get("url", ""))
        if not clean_url:
            self.rejection_counts["invalid_or_redirect_url"] += 1
            return False, None, "invalid_or_redirect_url"
        if self.rules.get("require_unique_origin_url", True) and clean_url in self.seen_urls:
            self.rejection_counts["duplicate_url"] += 1
            return False, None, "duplicate_url"

        title = TextSanitizer.clean_text(raw_article.get("title", ""), is_title=True)
        min_t = self.rules.get("min_title_length", 15)
        max_t = self.rules.get("max_title_length", 180)
        if not (min_t <= len(title) <= max_t) or len(title.split()) < 3:
            self.rejection_counts["title_length_invalid"] += 1
            return False, None, "title_length_invalid"

        norm_title = re.sub(r"[^a-z0-9]", "", title.lower())
        if self.rules.get("require_unique_title", True) and norm_title in self.seen_titles:
            self.rejection_counts["duplicate_title"] += 1
            return False, None, "duplicate_title"

        content = TextSanitizer.clean_text(raw_article.get("content", ""), is_title=False)
        min_c = self.rules.get("min_content_length", 250)
        max_c = self.rules.get("max_content_length", 25000)
        if len(content) > max_c:
            content = content[:max_c].rsplit(" ", 1)[0].strip()
        content_words = content.split()
        if len(content) < min_c or len(content_words) < 45:
            self.rejection_counts["content_length_invalid"] += 1
            return False, None, "content_length_invalid"

        min_d = self.rules.get("min_description_length", 60)
        max_d = self.rules.get("max_description_length", 1500)
        description = TextSanitizer.clean_text(raw_article.get("description", ""), is_title=False)
        if len(description) < min_d or description.lower() == title.lower():
            description = TextSanitizer.build_fallback_description(content, min_len=min_d, max_len=450)
        if len(description) > max_d:
            description = description[:max_d].rsplit(" ", 1)[0].strip()
        if not (min_d <= len(description) <= max_d):
            self.rejection_counts["description_length_invalid"] += 1
            return False, None, "description_length_invalid"

        if not self.is_english(title, f"{description} {content}"):
            self.rejection_counts["non_english_language"] += 1
            return False, None, "non_english_language"

        published_at, tz_name = self.standardize_datetime(raw_article.get("published_at"))
        source_name = raw_article.get("source", "News Desk").strip()
        author = self.clean_author(raw_article.get("author"), source_name)
        article_id = self.generate_article_id(clean_url)

        return True, {
            "article_id": article_id,
            "Title": title,
            "Source": source_name,
            "Origin": clean_url,
            "Content": content,
            "Time": published_at,
            "Author": author,
            "Description": description,
            "timezone": tz_name,
            "feed_category": raw_article.get("category", "General"),
            "word_count": len(content_words),
        }, "valid"
