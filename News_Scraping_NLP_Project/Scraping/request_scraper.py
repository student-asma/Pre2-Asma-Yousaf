"""
Request-Based News Article Scraper (Scraping/request_scraper.py)
Self-contained HTTP & DOM content extraction module for Step 1: Data Scraping.
"""

import json
import logging
import re
from typing import Any, Dict, List

import requests
from bs4 import BeautifulSoup

from Scraping.utils import TextSanitizer

logger = logging.getLogger("scraping_pipeline")


class ArticleScraper:
    """Extracts full article text and metadata from original news websites using HTTP requests."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.scraper_cfg = config.get("scraper_settings", {})
        self.timeout = self.scraper_cfg.get("request_timeout_sec", 10)
        self.user_agent = self.scraper_cfg.get(
            "user_agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        )

    def _create_session(self) -> requests.Session:
        session = requests.Session()
        session.headers.update({
            "User-Agent": self.user_agent,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        })
        return session

    @staticmethod
    def _extract_json_ld(soup: BeautifulSoup) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                raw_json = script.string or script.get_text()
                if not raw_json:
                    continue
                data = json.loads(raw_json.strip())
                items = data if isinstance(data, list) else [data]
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    if "@graph" in item and isinstance(item["@graph"], list):
                        items.extend(item["@graph"])
                        continue
                    item_type = str(item.get("@type", "")).lower()
                    if any(t in item_type for t in ["newsarticle", "article", "reportagenewsarticle", "blogposting"]):
                        if not result.get("title") and item.get("headline"):
                            result["title"] = str(item["headline"])
                        if not result.get("description") and item.get("description"):
                            result["description"] = str(item["description"])
                        if not result.get("content") and item.get("articleBody"):
                            result["content"] = str(item["articleBody"])
                        if not result.get("published_at") and (item.get("datePublished") or item.get("dateCreated")):
                            result["published_at"] = str(item.get("datePublished") or item.get("dateCreated"))
                        author_val = item.get("author")
                        if not result.get("author") and author_val:
                            if isinstance(author_val, dict):
                                result["author"] = str(author_val.get("name", ""))
                            elif isinstance(author_val, list) and author_val:
                                names = [str(a.get("name", a)) if isinstance(a, dict) else str(a) for a in author_val]
                                result["author"] = ", ".join(n for n in names if n)
                            elif isinstance(author_val, str):
                                result["author"] = author_val
            except Exception:
                continue
        return result

    @staticmethod
    def _extract_html_article(soup: BeautifulSoup, final_url: str) -> Dict[str, Any]:
        canonical_url = final_url
        canon_tag = soup.find("link", rel=lambda r: r and "canonical" in str(r).lower())
        if canon_tag and canon_tag.get("href", "").startswith(("http://", "https://")):
            canonical_url = canon_tag["href"].strip()
        else:
            og_url = soup.find("meta", property="og:url")
            if og_url and og_url.get("content", "").startswith(("http://", "https://")):
                canonical_url = og_url["content"].strip()

        ld_data = ArticleScraper._extract_json_ld(soup)

        title = ld_data.get("title", "")
        if not title:
            og_title = soup.find("meta", property="og:title")
            if og_title and og_title.get("content"):
                title = og_title["content"].strip()
            elif soup.find("h1"):
                title = soup.find("h1").get_text(" ", strip=True)
            elif soup.title and soup.title.string:
                title = soup.title.string.strip()

        description = ld_data.get("description", "")
        if not description:
            for meta_attr in [{"property": "og:description"}, {"name": "description"}, {"name": "twitter:description"}]:
                meta_tag = soup.find("meta", attrs=meta_attr)
                if meta_tag and meta_tag.get("content"):
                    description = meta_tag["content"].strip()
                    break

        author = ld_data.get("author", "")
        if not author:
            for meta_attr in [{"name": "author"}, {"property": "article:author"}, {"name": "byl"}]:
                meta_tag = soup.find("meta", attrs=meta_attr)
                if meta_tag and meta_tag.get("content"):
                    author = meta_tag["content"].strip()
                    break
            if not author:
                byline = soup.find(attrs={"class": re.compile(r"author|byline", re.I)})
                if byline:
                    author = byline.get_text(" ", strip=True)

        published_at = ld_data.get("published_at", "")
        if not published_at:
            for meta_attr in [
                {"property": "article:published_time"},
                {"name": "pubdate"},
                {"name": "publish-date"},
                {"itemprop": "datePublished"},
            ]:
                meta_tag = soup.find("meta", attrs=meta_attr)
                if meta_tag and meta_tag.get("content"):
                    published_at = meta_tag["content"].strip()
                    break
            if not published_at:
                time_tag = soup.find("time")
                if time_tag:
                    published_at = (time_tag.get("datetime") or time_tag.get_text(" ", strip=True)).strip()

        content = ld_data.get("content", "")
        if len(content) < 350:
            for noisy in soup.find_all(["script", "style", "nav", "header", "footer", "aside", "form", "figcaption", "iframe", "svg"]):
                noisy.decompose()
            containers = soup.select(
                "article, [itemprop='articleBody'], .article-body, .story-body, "
                ".entry-content, .post-content, .article__body, .caas-body, main"
            )
            paragraphs: List[str] = []
            for container in containers:
                p_tags = container.find_all("p")
                if len(p_tags) >= 3:
                    paragraphs.extend(p.get_text(" ", strip=True) for p in p_tags)
                    break
            if not paragraphs:
                paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
            dom_content = TextSanitizer.clean_paragraphs(paragraphs)
            if len(dom_content) > len(content):
                content = dom_content

        return {
            "url": canonical_url,
            "title": title,
            "description": description,
            "content": content,
            "author": author,
            "published_at": published_at,
        }

    def scrape_article(self, item: Dict[str, Any]) -> Dict[str, Any]:
        rss_url = item.get("url", "")
        source_name = item.get("source", "News Desk")
        category = item.get("category", "General")

        rss_title = item.get("rss_title", "")
        rss_desc = item.get("rss_description", "")
        rss_content = TextSanitizer.clean_text(item.get("rss_content", ""), is_title=False)
        rss_author = item.get("rss_author", "")
        rss_date = item.get("rss_published_at", "")

        if len(rss_content) >= 450 and "feedburner" not in rss_url.lower() and "feedproxy" not in rss_url.lower():
            return {
                "url": rss_url,
                "source": source_name,
                "category": category,
                "title": rss_title,
                "description": rss_desc,
                "content": rss_content,
                "author": rss_author,
                "published_at": rss_date,
            }

        session = self._create_session()
        page_data: Dict[str, Any] = {}
        try:
            resp = session.get(rss_url, timeout=self.timeout, allow_redirects=True)
            if resp.status_code == 200 and resp.content:
                html_str = resp.content.decode("utf-8", errors="replace")
                soup = BeautifulSoup(html_str, "html.parser")
                page_data = self._extract_html_article(soup, resp.url)
        except Exception as exc:
            logger.debug(f"HTTP fetch error for {rss_url}: {exc}")
        finally:
            session.close()

        best_content = page_data.get("content", "")
        if len(rss_content) > len(best_content):
            best_content = rss_content

        return {
            "url": page_data.get("url") or rss_url,
            "source": source_name,
            "category": category,
            "title": rss_title or page_data.get("title", ""),
            "description": rss_desc or page_data.get("description", ""),
            "content": best_content or rss_desc,
            "author": page_data.get("author") or rss_author,
            "published_at": rss_date or page_data.get("published_at", ""),
        }
