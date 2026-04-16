from __future__ import annotations

import argparse
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup


HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

OUTPUT_CSV = "Movie/raw_rt_movie_reviews.csv"

TV_SERIES_URLS = [
    "https://www.rottentomatoes.com/tv/breaking_bad",
    "https://www.rottentomatoes.com/tv/game_of_thrones",
    "https://www.rottentomatoes.com/tv/the_sopranos",
    "https://www.rottentomatoes.com/tv/chernobyl",
    "https://www.rottentomatoes.com/tv/band_of_brothers",
    "https://www.rottentomatoes.com/tv/stranger_things",
    "https://www.rottentomatoes.com/tv/sherlock",
    "https://www.rottentomatoes.com/tv/the-wire",
    "https://www.rottentomatoes.com/tv/mad-men",
    "https://www.rottentomatoes.com/tv/succession",
    "https://www.rottentomatoes.com/tv/the_boys_2019",
]

BAD_MOVIE_URLS = [
    "https://www.rottentomatoes.com/m/the_last_days_of_american_crime",
    "https://www.rottentomatoes.com/m/alarum",
    "https://www.rottentomatoes.com/m/left_behind_2014",
    "https://www.rottentomatoes.com/m/gotti_2018",
    "https://www.rottentomatoes.com/m/stratton",
    "https://www.rottentomatoes.com/m/precious_cargo_2016",
    "https://www.rottentomatoes.com/m/max_steel",
    "https://www.rottentomatoes.com/m/the_layover",
    "https://www.rottentomatoes.com/m/faster_2010",
    "https://www.rottentomatoes.com/m/and_soon_the_darkness_2010",
    "https://www.rottentomatoes.com/m/1110242-collateral_damage",
]


@dataclass(frozen=True)
class ReviewTarget:
    label: str
    media_kind: str
    base_url: str


@dataclass(frozen=True)
class ApiTarget:
    label: str
    media_kind: str
    source_url: str
    title: str
    title_url: str
    review_url: str
    api_url: str


def normalize_space(value: object) -> str:
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Crawl Rotten Tomatoes audience comments for selected TV series and bad-rated movies "
            "into a single comments CSV."
        )
    )
    parser.add_argument("--output", default=OUTPUT_CSV, help="Single output comments CSV.")
    parser.add_argument(
        "--wait-sec",
        type=float,
        default=0.35,
        help="Sleep time between requests.",
    )
    parser.add_argument(
        "--max-reviews-per-page",
        type=int,
        default=0,
        help="Limit reviews per TV season or movie review page. 0 means no limit.",
    )
    parser.add_argument(
        "--max-scan-seasons",
        type=int,
        default=15,
        help="Maximum season number to probe for each TV series.",
    )
    parser.add_argument(
        "--stop-after-miss",
        type=int,
        default=2,
        help="Stop probing seasons after this many consecutive misses.",
    )
    return parser.parse_args()


def request_text(session: requests.Session, url: str, wait_sec: float) -> str:
    response = session.get(url, headers=HEADERS, timeout=60)
    response.raise_for_status()
    time.sleep(wait_sec)
    return response.text


def request_json(
    session: requests.Session,
    url: str,
    referer: str,
    params: Optional[Dict[str, str]],
    wait_sec: float,
) -> Dict:
    response = session.get(
        url,
        headers={
            **HEADERS,
            "Referer": referer,
            "Accept": "application/json, text/plain, */*",
        },
        params=params,
        timeout=60,
    )
    response.raise_for_status()
    time.sleep(wait_sec)
    return response.json()


def extract_props_from_review_page(html_text: str) -> Optional[Dict]:
    soup = BeautifulSoup(html_text, "lxml")
    script = soup.select_one("page-media-reviews-manager script[data-json='props']")
    if script is None:
        script = soup.select_one("script[data-json='props']")
    if script is None:
        return None

    raw_json = script.get_text()
    if not raw_json:
        return None

    try:
        return json.loads(raw_json)
    except Exception:
        return None


def round_rating_to_5(raw_rating: object) -> Optional[int]:
    text = normalize_space(raw_rating)
    if not text:
        return None

    match = re.match(r"STAR_(\d+)(?:_(\d+))?$", text)
    if match:
        score = float(match.group(1))
        if match.group(2):
            score += float(f"0.{match.group(2)}")
        return int(round(max(1.0, min(5.0, score))))

    frac = re.search(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", text)
    if frac:
        num = float(frac.group(1))
        den = float(frac.group(2))
        if den > 0:
            score = (num / den) * 5.0
            return int(round(max(1.0, min(5.0, score))))

    try:
        numeric = float(text)
    except ValueError:
        return None

    if 0 < numeric <= 5:
        return int(round(numeric))
    if 5 < numeric <= 10:
        return int(round(numeric / 2.0))
    return None


def build_tv_api_target(base_url: str, props: Dict, season_number: int) -> Optional[ApiTarget]:
    vanity = props.get("vanity") or {}
    media = props.get("media") or {}

    ems_id = normalize_space(vanity.get("emsId") or media.get("emsId"))
    media_type = normalize_space(vanity.get("mediaType") or vanity.get("type"))
    series_title = normalize_space(media.get("seriesTitle"))

    if not ems_id or "tvseason" not in media_type.lower() or not series_title:
        return None

    season_slug = f"s{season_number:02d}"
    title_url = f"{base_url}/{season_slug}"
    review_url = f"{title_url}/reviews?type=user"
    api_url = f"https://www.rottentomatoes.com/napi/rtcf/v1/tv/seasons/{ems_id}/reviews"

    return ApiTarget(
        label=f"{series_title} Season {season_number:02d}",
        media_kind="tv",
        source_url=base_url,
        title=f"{series_title} | Season {season_number:02d}",
        title_url=title_url,
        review_url=review_url,
        api_url=api_url,
    )


def build_movie_api_target(base_url: str, props: Dict) -> Optional[ApiTarget]:
    vanity = props.get("vanity") or {}
    media = props.get("media") or {}

    ems_id = normalize_space(vanity.get("emsId") or media.get("emsId"))
    media_type = normalize_space(vanity.get("mediaType") or vanity.get("type"))
    title = normalize_space(vanity.get("title") or media.get("title"))

    if not ems_id or "movie" not in media_type.lower() or not title:
        return None

    review_url = f"{base_url}/reviews?type=user"
    api_url = f"https://www.rottentomatoes.com/napi/rtcf/v1/movies/{ems_id}/reviews"

    return ApiTarget(
        label=title,
        media_kind="movie",
        source_url=base_url,
        title=title,
        title_url=base_url,
        review_url=review_url,
        api_url=api_url,
    )


def discover_tv_seasons(
    session: requests.Session,
    base_url: str,
    wait_sec: float,
    max_scan_seasons: int,
    stop_after_miss: int,
) -> List[ApiTarget]:
    found: List[ApiTarget] = []
    misses = 0

    for season_number in range(1, max_scan_seasons + 1):
        review_url = f"{base_url}/s{season_number:02d}/reviews?type=user"
        try:
            html_text = request_text(session, review_url, wait_sec=wait_sec)
            props = extract_props_from_review_page(html_text)
        except Exception:
            props = None

        if props is None:
            misses += 1
            if found and misses >= stop_after_miss:
                break
            continue

        api_target = build_tv_api_target(base_url, props, season_number)
        if api_target is None:
            misses += 1
            if found and misses >= stop_after_miss:
                break
            continue

        found.append(api_target)
        misses = 0

    return found


def discover_movie_target(
    session: requests.Session,
    base_url: str,
    wait_sec: float,
) -> Optional[ApiTarget]:
    review_url = f"{base_url}/reviews?type=user"
    html_text = request_text(session, review_url, wait_sec=wait_sec)
    props = extract_props_from_review_page(html_text)
    if props is None:
        return None
    return build_movie_api_target(base_url, props)


def iter_default_targets() -> Iterable[ReviewTarget]:
    for url in TV_SERIES_URLS:
        yield ReviewTarget(label=url.rsplit("/", 1)[-1], media_kind="tv", base_url=url)
    for url in BAD_MOVIE_URLS:
        yield ReviewTarget(label=url.rsplit("/", 1)[-1], media_kind="movie", base_url=url)


def fetch_comments_for_api_target(
    session: requests.Session,
    target: ApiTarget,
    wait_sec: float,
    max_reviews_per_page: int,
) -> List[Dict]:
    rows: List[Dict] = []
    seen = set()
    cursor = ""
    page_index = 1

    while True:
        params = {"type": "audience"}
        if cursor:
            params["after"] = cursor

        payload = request_json(
            session=session,
            url=target.api_url,
            referer=target.review_url,
            params=params,
            wait_sec=wait_sec,
        )

        reviews = payload.get("reviews", [])
        for review in reviews:
            reviewer_name = normalize_space(review.get("displayName"))
            if not reviewer_name:
                reviewer_name = normalize_space((review.get("user") or {}).get("displayName"))

            rating = round_rating_to_5(review.get("rating"))
            comment = normalize_space(review.get("review"))

            if not reviewer_name or rating is None or not comment:
                continue

            dedupe_key = (
                target.title,
                target.review_url,
                reviewer_name,
                rating,
                comment,
            )
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)

            rows.append(
                {
                    "source_url": target.source_url,
                    "title": target.title,
                    "title_url": target.title_url,
                    "review_url": target.review_url,
                    "page_index": page_index,
                    "reviewer_name": reviewer_name,
                    "rating": rating,
                    "comment": comment,
                }
            )

            if max_reviews_per_page > 0 and len(rows) >= max_reviews_per_page:
                return rows

        page_info = payload.get("pageInfo") or {}
        has_next_page = bool(page_info.get("hasNextPage"))
        next_cursor = normalize_space(page_info.get("endCursor"))
        if not has_next_page or not next_cursor or next_cursor == cursor:
            break

        cursor = next_cursor
        page_index += 1

    return rows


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


def main() -> None:
    args = parse_args()
    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict] = []

    with requests.Session() as session:
        for target in iter_default_targets():
            print(f"[RT] Discovering: {target.base_url}")
            api_targets: List[ApiTarget] = []

            try:
                if target.media_kind == "tv":
                    api_targets = discover_tv_seasons(
                        session=session,
                        base_url=target.base_url,
                        wait_sec=args.wait_sec,
                        max_scan_seasons=max(args.max_scan_seasons, 1),
                        stop_after_miss=max(args.stop_after_miss, 1),
                    )
                else:
                    movie_target = discover_movie_target(
                        session=session,
                        base_url=target.base_url,
                        wait_sec=args.wait_sec,
                    )
                    if movie_target is not None:
                        api_targets = [movie_target]
            except Exception as exc:
                print(f"[RT ERROR] Discover failed for {target.base_url}: {exc}")
                continue

            if not api_targets:
                print(f"[RT] No review targets found for: {target.base_url}")
                continue

            for api_target in api_targets:
                try:
                    rows = fetch_comments_for_api_target(
                        session=session,
                        target=api_target,
                        wait_sec=args.wait_sec,
                        max_reviews_per_page=max(args.max_reviews_per_page, 0),
                    )
                    all_rows.extend(rows)
                    print(f"[RT] {api_target.label}: {len(rows)} comments")
                except Exception as exc:
                    print(f"[RT ERROR] {api_target.review_url}: {exc}")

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
