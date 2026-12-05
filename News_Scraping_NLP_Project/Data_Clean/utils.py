"""
Reusable Data Cleaning & Validation Utilities (Data_Clean/utils.py)
Implements all requirements for Step 2: Data Cleaning & Section 4.2:
- Missing value detection, imputation, and critical field filtering
- Multi-level duplicate detection (Exact URL, Canonical URL, Normalized Title, Content Fingerprint)
- Unicode NFKC normalization, mojibake encoding repair, and special character cleaning
- HTML tag, script, navigation text, and webpage boilerplate removal
- Date and time standardization to UTC (YYYY-MM-DD HH:MM:SS)
- URL validation and tracking parameter removal
- Detection of unusually short, empty, repetitive, or corrupted article content
"""

import hashlib
import html
import json
import os
import random
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import numpy as np
from bs4 import BeautifulSoup
from dateutil import parser as date_parser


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

# Mojibake & special character replacement map
ENCODING_REPLACEMENTS = {
    "Â£": "£",
    "Â€": "€",
    "Â ": " ",
    "â€™": "'",
    "â€˜": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€”": " - ",
    "â€“": "-",
    "â€¦": "...",
    "Ã©": "e",
    "Ã¨": "e",
    "Ã¡": "a",
    "Ã³": "o",
    "Ãº": "u",
    "Ã±": "n",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": " - ",
    "\u2026": "...",
    "\u00a0": " ",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
}

# Webpage navigation, boilerplate, and irrelevant promotional patterns
NAVIGATION_AND_BOILERPLATE_PATTERNS = [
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
    r"Sign up (?:here|for) .*?(?:newsletter|stories|alerts).*?\.?$",
    r"Those outside the UK can sign up here\s*\.?",
    r"Have you been affected by (?:the )?(?:issues|problems|story) .*?\?",
    r"Do you claim .*?\?\s*Share your experience\.?",
    r"Subscribe to .*?\.?$",
    r"Follow us on (?:Twitter|X|Facebook|Instagram|WhatsApp|Telegram|LinkedIn|Google News).*?\.?$",
    r"Listen to this article.*?(?:\d+\s*min)?",
    r"Skip to (?:main )?content",
    r"Share this article.*$",
    r"Copy link.*$",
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

PLACEHOLDER_VALUES = {"", "nan", "none", "null", "n/a", "na", "unknown", "undefined", "-"}


def set_reproducible_seed(seed: int = 42) -> None:
    """Fix random state for reproducible cleaning operations."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def load_cleaning_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """Load Data_Clean/config.json and fix random seed."""
    if config_path is None:
        config_path = str(Path(__file__).resolve().parent / "config.json")
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    set_reproducible_seed(cfg.get("random_seed", 42))
    return cfg


def is_missing_value(val: Any) -> bool:
    """Check if a field value is null, NaN, empty, or a placeholder string."""
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    s = str(val).strip().lower()
    return s in PLACEHOLDER_VALUES


def fix_encoding_and_normalize(text: str, use_nfkc: bool = True) -> Tuple[str, bool]:
    """
    Repair mojibake encoding errors, normalize Unicode (NFKC), and strip control characters.
    Returns: (cleaned_text, was_modified)
    """
    if not text:
        return "", False
    original = text

    for bad, good in ENCODING_REPLACEMENTS.items():
        if bad in text:
            text = text.replace(bad, good)

    if use_nfkc:
        text = unicodedata.normalize("NFKC", text)

    # Remove non-printable control characters while keeping normal whitespace
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C" or ch in "\n\t ")
    return text, (text != original)


def strip_html_and_boilerplate(text: str, is_title: bool = False) -> Tuple[str, bool, bool]:
    """
    Remove HTML tags/entities, scripts, navigation text, and publisher boilerplate.
    Returns: (cleaned_text, html_removed, boilerplate_removed)
    """
    if not text:
        return "", False, False

    before_html = text
    unescaped = html.unescape(str(text))
    if "<" in unescaped and ">" in unescaped:
        soup = BeautifulSoup(unescaped, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "aside", "figure", "figcaption", "noscript", "form", "button"]):
            tag.decompose()
        unescaped = soup.get_text(separator=" ")
    unescaped = html.unescape(unescaped)
    html_removed = (unescaped != before_html)

    before_bp = unescaped
    cleaned = unescaped
    if not is_title:
        cleaned = DATELINE_PREFIX_REGEX.sub("", cleaned)

    for pattern in NAVIGATION_AND_BOILERPLATE_PATTERNS:
        cleaned = re.sub(pattern, " ", cleaned, flags=re.IGNORECASE | re.MULTILINE)

    if is_title:
        cleaned = re.sub(
            r"\s+(?:[-|–—]\s*(?:BBC(?:\s+News|\s+Sport)?|Al\s+Jazeera|The\s+Guardian|TechCrunch|"
            r"CNBC|ESPN|NPR|Politico|The\s+Hill|ScienceDaily|Reuters|Dawn|The\s+Independent|"
            r"Wired|The\s+Verge|Ars\s+Technica|VentureBeat|CBS\s+Sports|Sky\s+Sports))\s*$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )

    cleaned = re.sub(r"\[[^\]]{0,35}\]", " ", cleaned)
    boilerplate_removed = (cleaned != before_bp)

    # Normalize whitespace formatting
    cleaned = re.sub(r"[\r\n\t]+", " ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    cleaned = cleaned.strip(" -–—|:;•*")

    return cleaned, html_removed, boilerplate_removed


def validate_and_clean_url(url: Any, strip_tracking: bool = True) -> Optional[str]:
    """Validate URL structure, reject redirect wrappers, and normalize canonical Origin URL."""
    if is_missing_value(url):
        return None
    url_str = str(url).strip()
    if not url_str.startswith(("http://", "https://")):
        return None

    try:
        parsed = urlparse(url_str)
        domain = parsed.netloc.lower()
        if not domain or "." not in domain or " " in domain:
            return None

        for bad_domain in REDIRECT_DOMAINS:
            if domain == bad_domain or domain.endswith("." + bad_domain):
                return None

        if strip_tracking and parsed.query:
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


def standardize_datetime_utc(raw_time: Any, fmt: str = "%Y-%m-%d %H:%M:%S") -> Optional[str]:
    """Validate and standardize publication timestamp into uniform UTC format."""
    if is_missing_value(raw_time):
        return None
    try:
        dt_obj = date_parser.parse(str(raw_time).strip())
        if dt_obj.tzinfo is not None:
            dt_utc = dt_obj.astimezone(timezone.utc)
        else:
            dt_utc = dt_obj.replace(tzinfo=timezone.utc)
        return dt_utc.strftime(fmt)
    except Exception:
        return None


def build_summary_from_content(content: str, min_len: int = 60, max_len: int = 450) -> str:
    """Impute a missing or overly short Description from the opening sentences of Content."""
    if not content:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+", content)
    parts: List[str] = []
    cur_len = 0
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 20:
            continue
        if cur_len + len(sent) + 1 > max_len and cur_len >= min_len:
            break
        parts.append(sent)
        cur_len += len(sent) + 1
        if cur_len >= 180 and len(parts) >= 2:
            break
    summary = " ".join(parts).strip()
    if len(summary) < min_len:
        summary = content[:max_len].rsplit(" ", 1)[0].strip()
    return summary


def is_corrupted_or_low_quality(
    title: str,
    description: str,
    content: str,
    thresholds: Dict[str, Any],
) -> Tuple[bool, str]:
    """
    Check if an article has unusually short, empty, repetitive, non-English, or corrupted content.
    Returns: (is_invalid, rejection_reason)
    """
    min_t = thresholds.get("min_title_chars", 15)
    max_t = thresholds.get("max_title_chars", 180)
    min_tw = thresholds.get("min_title_words", 3)
    if not (min_t <= len(title) <= max_t) or len(title.split()) < min_tw:
        return True, "invalid_or_short_title"

    min_d = thresholds.get("min_description_chars", 60)
    max_d = thresholds.get("max_description_chars", 1500)
    if not (min_d <= len(description) <= max_d):
        return True, "invalid_or_short_description"

    min_c = thresholds.get("min_content_chars", 300)
    max_c = thresholds.get("max_content_chars", 25000)
    if len(content) < min_c or len(content) > max_c:
        return True, "unusually_short_or_long_content"

    words = content.split()
    min_cw = thresholds.get("min_content_words", 50)
    if len(words) < min_cw:
        return True, "insufficient_word_count"

    # Sentence count check
    sentences = [s for s in re.split(r"[.!?]+", content) if len(s.strip().split()) >= 4]
    if len(sentences) < thresholds.get("min_content_sentences", 3):
        return True, "insufficient_sentence_structure"

    # Alphabetic ratio & lexical diversity check (detects corrupted/garbage or repetitive text)
    non_space = [c for c in content if not c.isspace()]
    if not non_space:
        return True, "empty_content"

    alpha_ratio = sum(1 for c in non_space if c.isalpha()) / len(non_space)
    if alpha_ratio < thresholds.get("min_alpha_char_ratio", 0.70):
        return True, "corrupted_or_low_alpha_ratio"

    ascii_ratio = sum(1 for c in non_space if ord(c) < 128) / len(non_space)
    if ascii_ratio < thresholds.get("min_ascii_printable_ratio", 0.92):
        return True, "non_english_or_encoding_corruption"

    lower_words = re.findall(r"\b[a-z]+\b", content.lower())
    if not lower_words:
        return True, "corrupted_word_tokens"

    # Check lexical diversity on first 200 words so long articles aren't penalized
    sample_words = lower_words[:200]
    unique_ratio = len(set(sample_words)) / len(sample_words)
    if unique_ratio < thresholds.get("min_unique_word_ratio", 0.22):
        return True, "repetitive_or_corrupted_content"

    stop_hits = sum(1 for w in sample_words if w in ENGLISH_STOPWORDS)
    if stop_hits < thresholds.get("min_english_stopwords", 4):
        return True, "non_english_language_content"

    return False, "valid"
