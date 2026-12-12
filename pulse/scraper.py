"""Google Play data collection (no API key needed)."""
from datetime import date

import pandas as pd
from google_play_scraper import Sort, app as app_details, reviews, search

from . import cache

SAMPLE_MODES = {
    "Newest (live pulse, last few days)": "newest",
    "Most relevant (spans months)": "relevant",
    "Mixed (half each)": "mixed",
}


def _meta(d: dict) -> dict:
    return {
        "app_id": d.get("appId"),
        "title": d.get("title"),
        "icon": d.get("icon"),
        "score": d.get("score"),
        "installs": d.get("installs"),
        "developer": d.get("developer"),
    }


def find_app(query: str, country: str = "in") -> dict | None:
    """Turn a name like 'zepto' (or a package id like 'com.zeptoconsumerapp') into app metadata."""
    q = query.strip()
    if not q:
        return None
    # A package id has dots and no spaces: look it up directly.
    if "." in q and " " not in q:
        try:
            return _meta(app_details(q, lang="en", country=country))
        except Exception:
            pass
    results = [r for r in search(q, lang="en", country=country, n_hits=5) if r.get("appId")]
    return _meta(results[0]) if results else None


def _fetch(app_id: str, sort: Sort, count: int, country: str) -> list[dict]:
    result, _ = reviews(app_id, lang="en", country=country, sort=sort, count=count)
    return result


def fetch_reviews(app_id: str, count: int = 300, mode: str = "mixed", country: str = "in") -> pd.DataFrame:
    """Fetch reviews into a clean DataFrame. Cached per app/settings for the day."""
    key = f"{app_id}|{count}|{mode}|{country}|{date.today()}"
    rows = cache.load("reviews", key)
    if rows is None:
        if mode == "newest":
            raw = _fetch(app_id, Sort.NEWEST, count, country)
        elif mode == "relevant":
            raw = _fetch(app_id, Sort.MOST_RELEVANT, count, country)
        else:  # mixed: newest shows what's happening now, relevant gives a long time span
            half = count // 2
            raw = _fetch(app_id, Sort.NEWEST, half, country) + _fetch(app_id, Sort.MOST_RELEVANT, count - half, country)
        rows = [
            {
                "review_id": r["reviewId"],
                "date": r["at"],
                "rating": r["score"],
                "text": (r.get("content") or "").strip(),
                "thumbs_up": r.get("thumbsUpCount", 0),
                "app_version": r.get("appVersion") or r.get("reviewCreatedVersion"),
                "replied": bool(r.get("replyContent")),
            }
            for r in raw
        ]
        cache.save("reviews", key, rows)

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates("review_id")
    df = df[df["text"].str.len() > 0]
    return df.sort_values("date").reset_index(drop=True)
