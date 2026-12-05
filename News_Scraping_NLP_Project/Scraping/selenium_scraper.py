"""
Browser-Automation-Based Scraper (Scraping/selenium_scraper.py)
Self-contained headless browser automation (Playwright Chromium & Selenium WebDriver)
for dynamically rendered JavaScript news webpages.
"""

import logging
from typing import Any, Dict, Optional

from bs4 import BeautifulSoup

from Scraping.request_scraper import ArticleScraper

logger = logging.getLogger("scraping_pipeline")


class BrowserAutomationScraper:
    """Handles dynamically rendered news webpages using headless browser automation."""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.timeout = config.get("scraper_settings", {}).get("request_timeout_sec", 15)
        self.headless = config.get("scraper_settings", {}).get("playwright_headless", True)
        self.user_agent = config.get("scraper_settings", {}).get(
            "user_agent",
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36",
        )

    def scrape_with_playwright(self, url: str) -> Optional[Dict[str, Any]]:
        """Render page with Playwright Headless Chromium and extract article content."""
        try:
            from playwright.sync_api import sync_playwright

            with sync_playwright() as pw:
                browser = pw.chromium.launch(headless=self.headless)
                context = browser.new_context(user_agent=self.user_agent)
                page = context.new_page()
                page.goto(url, wait_until="domcontentloaded", timeout=self.timeout * 1000)
                final_url = page.url
                html_text = page.content()
                browser.close()

            soup = BeautifulSoup(html_text, "html.parser")
            return ArticleScraper._extract_html_article(soup, final_url)
        except Exception as exc:
            logger.debug(f"Playwright browser automation skipped for {url}: {exc}")
            return None

    def scrape_with_selenium(self, url: str) -> Optional[Dict[str, Any]]:
        """Render page with Selenium Headless Chrome WebDriver and extract article content."""
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options

            options = Options()
            options.add_argument("--headless=new")
            options.add_argument("--disable-gpu")
            options.add_argument("--no-sandbox")
            options.add_argument(f"--user-agent={self.user_agent}")

            driver = webdriver.Chrome(options=options)
            driver.set_page_load_timeout(self.timeout)
            try:
                driver.get(url)
                final_url = driver.current_url
                html_source = driver.page_source
            finally:
                driver.quit()

            soup = BeautifulSoup(html_source, "html.parser")
            return ArticleScraper._extract_html_article(soup, final_url)
        except Exception as exc:
            logger.debug(f"Selenium browser automation skipped for {url}: {exc}")
            return None

    def scrape_dynamic_page(self, url: str) -> Optional[Dict[str, Any]]:
        """Try Playwright first, then fall back to Selenium WebDriver."""
        result = self.scrape_with_playwright(url)
        if result and len(result.get("content", "")) >= 250:
            return result
        return self.scrape_with_selenium(url)
