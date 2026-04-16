from __future__ import annotations

import argparse
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
from bs4 import BeautifulSoup
from selenium import webdriver
from selenium.webdriver.chrome.options import Options as ChromeOptions
from selenium.webdriver.common.by import By


OUTPUT_CSV = "Movie/raw_imdb_movie_reviews.csv"


@dataclass(frozen=True)
class ImdbTarget:
    source_url: str
    title: str
    imdb_id: str
    media_kind: str


TARGETS: List[ImdbTarget] = [
    ImdbTarget("https://www.rottentomatoes.com/tv/breaking_bad", "Breaking Bad", "tt0903747", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/game_of_thrones", "Game of Thrones", "tt0944947", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/the_sopranos", "The Sopranos", "tt0141842", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/chernobyl", "Chernobyl", "tt7366338", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/band_of_brothers", "Band of Brothers", "tt0185906", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/stranger_things", "Stranger Things", "tt4574334", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/sherlock", "Sherlock", "tt1475582", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/the-wire", "The Wire", "tt0306414", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/mad-men", "Mad Men", "tt0804503", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/succession", "Succession", "tt7660850", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/tv/the_boys_2019", "The Boys", "tt1190634", "tv"),
    ImdbTarget("https://www.rottentomatoes.com/m/the_last_days_of_american_crime", "The Last Days of American Crime", "tt1552211", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/alarum", "Alarum", "tt31456973", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/left_behind_2014", "Left Behind", "tt2467046", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/gotti_2018", "Gotti", "tt1801552", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/stratton", "Stratton", "tt3567666", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/precious_cargo_2016", "Precious Cargo", "tt4651410", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/max_steel", "Max Steel", "tt1472584", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/the_layover", "The Layover", "tt4565520", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/faster_2010", "Faster", "tt1433108", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/and_soon_the_darkness_2010", "And Soon the Darkness", "tt1391034", "movie"),
    ImdbTarget("https://www.rottentomatoes.com/m/1110242-collateral_damage", "Collateral Damage", "tt0233469", "movie"),
]

HEADERS_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/122.0.0.0 Safari/537.36"
)


def normalize_space(value: object) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def rating_10_to_5(value: object) -> Optional[int]:
    text = normalize_space(value)
    if not text:
        return None

    match = re.search(r"\d+(?:\.\d+)?", text)
    if not match:
        return None

    score_10 = float(match.group(0))
    if score_10 <= 0:
        return None

    score_5 = max(1.0, min(5.0, score_10 / 2.0))
    return int(round(score_5))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Crawl IMDb user reviews for selected TV series and bad-rated movies "
            "into a single comments CSV."
        )
    )
    parser.add_argument(
        "--output",
        default=str(Path(__file__).with_name("raw_imdb_movie_reviews.csv")),
        help="Single output comments CSV.",
    )
    parser.add_argument(
        "--wait-sec",
        type=float,
        default=3.0,
        help="Wait time after opening page or clicking load-more.",
    )
    parser.add_argument(
        "--max-load-more-clicks",
        type=int,
        default=6,
        help="Maximum number of IMDb load-more clicks per title.",
    )
    parser.add_argument(
        "--max-reviews-per-title",
        type=int,
        default=0,
        help="Limit comments per title. 0 means keep all loaded comments.",
    )
    parser.add_argument(
        "--show-browser",
        action="store_true",
        help="Run Selenium with visible browser.",
    )
    return parser.parse_args()


def make_driver(headless: bool) -> webdriver.Chrome:
    options = ChromeOptions()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--disable-gpu")
    options.add_argument("--no-sandbox")
    options.add_argument("--window-size=1600,2400")
    options.add_argument(f"user-agent={HEADERS_USER_AGENT}")
    return webdriver.Chrome(options=options)


def review_url_for(target: ImdbTarget) -> str:
    return f"https://www.imdb.com/title/{target.imdb_id}/reviews/"


def product_url_for(target: ImdbTarget) -> str:
    return f"https://www.imdb.com/title/{target.imdb_id}/"


def try_click_load_more(driver: webdriver.Chrome) -> bool:
    selectors = [
        "button.ipc-see-more__button",
        "button[data-testid='load-more-trigger']",
    ]
    for selector in selectors:
        buttons = driver.find_elements(By.CSS_SELECTOR, selector)
        for button in buttons:
            if not button.is_displayed() or not button.is_enabled():
                continue
            try:
                driver.execute_script("arguments[0].click();", button)
                return True
            except Exception:
                continue
    return False


def extract_title_from_page(soup: BeautifulSoup, fallback: str) -> str:
    title_tag = soup.title
    if title_tag:
        title_text = normalize_space(title_tag.get_text(" ", strip=True))
        if title_text:
            title_text = re.sub(r"\s+-\s+User reviews\s+-\s+IMDb$", "", title_text, flags=re.I)
            title_text = re.sub(r"\s+\(\d{4}.*\)$", "", title_text).strip()
            title_text = re.sub(r"\s+\(TV Series.*\)$", "", title_text).strip()
            title_text = re.sub(r"\s+\(TV Mini Series.*\)$", "", title_text).strip()
            title_text = normalize_space(title_text)
            if title_text and title_text.lower() != "user reviews":
                return title_text

    selectors = [
        "section[data-testid='hero-parent'] h1",
        "h1",
        '[data-testid="hero__pageTitle"]',
    ]
    for selector in selectors:
        node = soup.select_one(selector)
        if node:
            text = normalize_space(node.get_text(" ", strip=True))
            if text:
                text = re.sub(r"\s+-\s+User reviews$", "", text, flags=re.I)
                if text.lower() != "user reviews":
                    return text
    return fallback


def parse_review_blocks(
    soup: BeautifulSoup,
    target: ImdbTarget,
    review_url: str,
    max_reviews_per_title: int,
) -> List[Dict]:
    title = extract_title_from_page(soup, fallback=target.title)
    title_url = product_url_for(target)
    blocks = soup.select(
        "div.review-container, article.user-review-item, div.ipc-list-card--border-line"
    )

    rows: List[Dict] = []
    seen = set()
    for block in blocks:
        comment = ""
        for selector in [
            '[data-testid="review-overflow"]',
            ".show-more__control",
            ".content .text",
            ".ipc-html-content-inner-div",
        ]:
            node = block.select_one(selector)
            if node:
                comment = normalize_space(node.get_text(" ", strip=True))
                break

        raw_rating = ""
        for selector in [
            '[data-testid="review-rating"] span',
            ".ipc-rating-star--rating",
            ".rating-other-user-rating span",
        ]:
            node = block.select_one(selector)
            if node:
                raw_rating = normalize_space(node.get_text(" ", strip=True))
                break
        rating = rating_10_to_5(raw_rating)

        reviewer_name = ""
        for selector in [
            '[data-testid="author-link"]',
            "a[href*='/user/']",
            ".display-name-link",
        ]:
            node = block.select_one(selector)
            if node:
                reviewer_name = normalize_space(node.get_text(" ", strip=True))
                if reviewer_name:
                    break

        if not comment or rating is None or not reviewer_name:
            continue

        dedupe_key = (title, review_url, reviewer_name, rating, comment)
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)

        rows.append(
            {
                "source_url": target.source_url,
                "title": title,
                "title_url": title_url,
                "review_url": review_url,
                "page_index": 1,
                "reviewer_name": reviewer_name,
                "rating": rating,
                "comment": comment,
            }
        )

        if max_reviews_per_title > 0 and len(rows) >= max_reviews_per_title:
            break

    return rows


def crawl_target(
    driver: webdriver.Chrome,
    target: ImdbTarget,
    wait_sec: float,
    max_load_more_clicks: int,
    max_reviews_per_title: int,
) -> List[Dict]:
    review_url = review_url_for(target)
    driver.get(review_url)
    time.sleep(wait_sec)

    for _ in range(max(max_load_more_clicks, 0)):
        clicked = try_click_load_more(driver)
        if not clicked:
            break
        time.sleep(wait_sec)

    soup = BeautifulSoup(driver.page_source, "lxml")
    return parse_review_blocks(
        soup=soup,
        target=target,
        review_url=review_url,
        max_reviews_per_title=max_reviews_per_title,
    )


def build_dataframe(rows: List[Dict]) -> pd.DataFrame:
    columns = [
        "source_url",
        "title",
        "title_url",
        "review_url",
        "page_index",
        "reviewer_name",
        "rating",
        "comment",
    ]
    if not rows:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(rows)
    for column in columns:
        if column not in df.columns:
            df[column] = ""
    df = df[columns].copy()

    for column in ["source_url", "title", "title_url", "review_url", "reviewer_name", "comment"]:
        df[column] = df[column].fillna("").astype(str).apply(normalize_space)

    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df[
        df["title"].ne("")
        & df["review_url"].ne("")
        & df["reviewer_name"].ne("")
        & df["comment"].ne("")
        & df["rating"].notna()
    ].copy()
    df["rating"] = df["rating"].astype(int)

    df = df.drop_duplicates(
        subset=["title", "review_url", "reviewer_name", "rating", "comment"]
    ).reset_index(drop=True)
    return df


def iter_targets() -> Iterable[ImdbTarget]:
    yield from TARGETS


def main() -> None:
    args = parse_args()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict] = []
    driver = make_driver(headless=not args.show_browser)
    try:
        for target in iter_targets():
            try:
                rows = crawl_target(
                    driver=driver,
                    target=target,
                    wait_sec=args.wait_sec,
                    max_load_more_clicks=args.max_load_more_clicks,
                    max_reviews_per_title=args.max_reviews_per_title,
                )
                all_rows.extend(rows)
                print(f"[IMDb] {target.title}: {len(rows)} comments")
            except Exception as exc:
                print(f"[IMDb ERROR] {target.title}: {exc}")
    finally:
        driver.quit()

    df = build_dataframe(all_rows)
    df.to_csv(output_path, index=False, encoding="utf-8-sig")

    print(f"\nSaved: {output_path}")
    print(f"Rows: {len(df)}")
    if not df.empty:
        print("\nRating counts:")
        print(df["rating"].value_counts().sort_index())
        print("\nSample:")
        print(df[["title", "rating"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
