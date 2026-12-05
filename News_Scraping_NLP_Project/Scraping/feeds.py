"""
Multi-Tier RSS Feed & XML Sitemap Collector (Scraping/feeds.py)
Self-contained feed management module for Step 1: Data Scraping.
"""

import gzip
import logging
import re
import time
from typing import Any, Dict, Generator, List, Optional, Set, Tuple
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

from Scraping.utils import RobotsTxtManager

try:
    import feedparser
    HAS_FEEDPARSER = True
except ImportError:
    HAS_FEEDPARSER = False

logger = logging.getLogger("scraping_pipeline")


class FeedCollector:
    """Discovers and parses RSS/Atom feeds, paginated feeds, and publisher XML sitemaps."""

    def __init__(self, config: Dict[str, Any], seen_urls: Set[str]):
        self.config = config
        self.scraper_cfg = config.get("scraper_settings", {})
        self.seen_urls = seen_urls
        self.timeout = self.scraper_cfg.get("request_timeout_sec", 10)
        self.max_pages = self.scraper_cfg.get("max_rss_pages_per_feed", 350)

        self.session = requests.Session()
        user_agent = self.scraper_cfg.get(
            "user_agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        )
        self.session.headers.update({
            "User-Agent": user_agent,
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, text/html, */*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })
        self.robots_manager = RobotsTxtManager(user_agent=user_agent)

    def fetch_feed_xml(self, feed_url: str) -> Optional[str]:
        retries = self.scraper_cfg.get("max_retries", 1)
        for attempt in range(retries + 1):
            try:
                resp = self.session.get(feed_url, timeout=self.timeout, allow_redirects=True)
                if resp.status_code == 200 and resp.content:
                    raw_bytes = resp.content
                    if feed_url.lower().endswith(".gz") or raw_bytes[:2] == b"\x1f\x8b":
                        try:
                            raw_bytes = gzip.decompress(raw_bytes)
                        except Exception:
                            pass
                    text = raw_bytes.decode("utf-8", errors="replace")
                    if text.strip():
                        return text
                if resp.status_code in (404, 410, 403):
                    return None
            except Exception as exc:
                if attempt < retries:
                    time.sleep(1.5)
                else:
                    logger.debug(f"Feed fetch failed ({feed_url}): {exc}")
        return None

    def discover_publisher_sitemap_articles(
        self,
        base_feed_url: str,
        source_name: str,
        category_name: str,
        completed_feeds: Set[str],
    ) -> Generator[List[Dict[str, Any]], None, None]:
        parsed = urlparse(base_feed_url)
        if not parsed.scheme or not parsed.netloc:
            return
        domain = parsed.netloc.lower()
        origin = f"{parsed.scheme}://{parsed.netloc}"

        multi_topic_domains = {
            "feeds.bbci.co.uk", "www.bbc.co.uk", "www.bbc.com",
            "www.theguardian.com", "www.independent.co.uk",
            "www.aljazeera.com", "feeds.npr.org", "www.npr.org", "www.dawn.com"
        }
        category_url_keywords = {
            "Politics_World": ["/politics/", "/world/", "/government/", "/diplomacy/", "/elections/", "/uk-politics/", "/us-politics/"],
            "Technology_AI": ["/technology/", "/tech/", "/ai/", "/artificial-intelligence/", "/cybersecurity/", "/computing/"],
            "Business_Finance": ["/business/", "/economy/", "/economics/", "/finance/", "/markets/", "/companies/"],
            "Sports": ["/sport/", "/sports/", "/football/", "/soccer/", "/cricket/", "/tennis/", "/formula1/", "/nba/", "/nfl/"],
            "Health_Science": ["/health/", "/science/", "/environment/", "/medicine/", "/space/", "/biology/", "/climate/"],
            "Entertainment_Culture": ["/culture/", "/film/", "/music/", "/tv-and-radio/", "/entertainment/", "/arts/", "/movies/", "/books/"],
            "Environment_Energy": ["/environment/", "/climate", "/energy/", "/wildlife/", "/sustainability/", "/renewable/"],
        }
        is_multi_topic = any(domain == d or domain.endswith("." + d) for d in multi_topic_domains)
        required_slugs = category_url_keywords.get(category_name, [])

        # Check robots.txt for official Sitemap: declarations first, then standard sitemap paths
        robots_sitemaps = self.robots_manager.get_robots_sitemaps(origin, self.session)
        sitemap_indexes = robots_sitemaps + [
            f"{origin}/sitemap_index.xml",
            f"{origin}/sitemap.xml",
            f"{origin}/wp-sitemap.xml",
            f"{origin}/post-sitemap.xml",
            f"{origin}/news-sitemap.xml",
            f"{origin}/sitemaps/index.xml",
        ]

        sub_sitemaps: List[str] = []
        for idx_url in sitemap_indexes:
            xml_text = self.fetch_feed_xml(idx_url)
            if not xml_text:
                continue
            if "<urlset" in xml_text and "<sitemap" not in xml_text:
                sub_sitemaps.append(idx_url)
                break
            if "<sitemap" not in xml_text:
                continue
            locs = re.findall(r"<loc>\s*(https?://[^<\s]+)\s*</loc>", xml_text, flags=re.I)
            for loc in locs:
                loc_l = loc.lower()
                if any(k in loc_l for k in ["post", "article", "news", "story", "archive", "sitemap"]):
                    if not any(skip in loc_l for skip in ["tag", "author", "category", "page", "image", "video", "topic", "user"]):
                        sub_sitemaps.append(loc.strip())
            if sub_sitemaps:
                break

        selected_sitemaps = (sub_sitemaps[:40] + sub_sitemaps[-40:]) if len(sub_sitemaps) > 80 else sub_sitemaps

        for sm_url in selected_sitemaps:
            feed_key = f"{category_name}::SITEMAP::{sm_url}"
            if feed_key in completed_feeds:
                continue
            sm_xml = self.fetch_feed_xml(sm_url)
            if not sm_xml:
                continue

            urls = re.findall(r"<loc>\s*(https?://[^<\s]+)\s*</loc>", sm_xml, flags=re.I)
            batch: List[Dict[str, Any]] = []
            for u in urls:
                u = u.strip()
                if u in self.seen_urls or u.endswith((".xml", ".jpg", ".png")):
                    continue
                path_lower = urlparse(u).path.lower()
                if len([p for p in path_lower.split("/") if p]) < 2:
                    continue
                if is_multi_topic and required_slugs and not any(slug in path_lower for slug in required_slugs):
                    continue
                batch.append({
                    "url": u,
                    "source": source_name,
                    "category": category_name,
                    "rss_title": "",
                    "rss_description": "",
                    "rss_content": "",
                    "rss_author": "",
                    "rss_published_at": "",
                })
                if len(batch) >= 60:
                    yield batch
                    batch = []
            if batch:
                yield batch
            completed_feeds.add(feed_key)

    def parse_rss_content(self, xml_text: str, source_name: str, category: str) -> Tuple[int, List[Dict[str, Any]]]:
        items: List[Dict[str, Any]] = []
        total_entries = 0
        if not xml_text:
            return 0, items

        if HAS_FEEDPARSER:
            try:
                parsed = feedparser.parse(xml_text)
                total_entries = len(parsed.entries)
                for entry in parsed.entries:
                    link = entry.get("link", "").strip()
                    if "feedburner_origlink" in entry and entry["feedburner_origlink"]:
                        link = entry["feedburner_origlink"].strip()
                    if not link or link in self.seen_urls:
                        continue
                    content_encoded = ""
                    if "content" in entry and isinstance(entry["content"], list):
                        content_encoded = " ".join(c.get("value", "") for c in entry["content"] if c.get("value"))
                    items.append({
                        "url": link,
                        "source": source_name,
                        "category": category,
                        "rss_title": entry.get("title", "").strip(),
                        "rss_description": entry.get("summary", "") or entry.get("description", ""),
                        "rss_content": content_encoded,
                        "rss_author": entry.get("author", ""),
                        "rss_published_at": entry.get("published", "") or entry.get("updated", "") or entry.get("pubDate", ""),
                    })
                if total_entries > 0:
                    return total_entries, items
            except Exception as exc:
                logger.debug(f"feedparser error on {source_name}: {exc}")

        try:
            soup = BeautifulSoup(xml_text, "xml")
            entries = soup.find_all(["item", "entry"])
            total_entries = len(entries)
            for entry in entries:
                orig_link_tag = entry.find("origLink")
                link_tag = entry.find("link")
                link = (
                    orig_link_tag.text.strip()
                    if (orig_link_tag and orig_link_tag.text)
                    else ((link_tag.get("href") or link_tag.text or "").strip() if link_tag else "")
                )
                if not link or link in self.seen_urls:
                    continue
                title_tag = entry.find("title")
                desc_tag = entry.find(["description", "summary"])
                content_tag = entry.find(["encoded", "content:encoded", "content"])
                author_tag = entry.find(["creator", "dc:creator", "author", "name"])
                date_tag = entry.find(["pubDate", "published", "updated", "dc:date"])
                items.append({
                    "url": link,
                    "source": source_name,
                    "category": category,
                    "rss_title": title_tag.text.strip() if title_tag else "",
                    "rss_description": desc_tag.text.strip() if desc_tag else "",
                    "rss_content": content_tag.text.strip() if content_tag else "",
                    "rss_author": author_tag.text.strip() if author_tag else "",
                    "rss_published_at": date_tag.text.strip() if date_tag else "",
                })
        except Exception as exc:
            logger.debug(f"Fallback XML parse error on {source_name}: {exc}")

        return total_entries, items

    @staticmethod
    def build_paged_feed_url(base_url: str, page_num: int) -> str:
        if page_num <= 1:
            return base_url
        sep = "&" if "?" in base_url else "?"
        return f"{base_url}{sep}paged={page_num}"

    def stream_category_candidates(
        self,
        category_name: str,
        completed_feeds: Set[str],
    ) -> Generator[List[Dict[str, Any]], None, None]:
        cat_cfg = self.config.get("categories", {}).get(category_name, {})
        feeds = cat_cfg.get("rss_feeds", []) if isinstance(cat_cfg, dict) else []
        if not feeds:
            return

        for feed_info in feeds:
            source_name = feed_info.get("source", category_name)
            base_url = feed_info.get("url", "")
            if not base_url:
                continue
            feed_key = f"{category_name}::1::{base_url}"
            if feed_key in completed_feeds:
                continue
            xml_text = self.fetch_feed_xml(base_url)
            if xml_text:
                _, batch = self.parse_rss_content(xml_text, source_name, category_name)
                if batch:
                    yield batch

        paginated_feeds = [f for f in feeds if f.get("paginated", False)]
        active_paginated = {f["url"]: True for f in paginated_feeds}

        for page_num in range(2, self.max_pages + 1):
            any_active = False
            for feed_info in paginated_feeds:
                base_url = feed_info["url"]
                if not active_paginated.get(base_url, False):
                    continue
                any_active = True
                source_name = feed_info.get("source", category_name)
                paged_url = self.build_paged_feed_url(base_url, page_num)
                feed_key = f"{category_name}::{page_num}::{base_url}"
                if feed_key in completed_feeds:
                    continue
                xml_text = self.fetch_feed_xml(paged_url)
                if not xml_text:
                    active_paginated[base_url] = False
                    continue
                total_entries, batch = self.parse_rss_content(xml_text, source_name, category_name)
                if total_entries == 0:
                    active_paginated[base_url] = False
                    continue
                completed_feeds.add(feed_key)
                if batch:
                    yield batch
            if not any_active:
                break

        for feed_info in feeds:
            source_name = feed_info.get("source", category_name)
            base_url = feed_info.get("url", "")
            if not base_url:
                continue
            for batch in self.discover_publisher_sitemap_articles(
                base_url, source_name, category_name, completed_feeds
            ):
                yield batch
