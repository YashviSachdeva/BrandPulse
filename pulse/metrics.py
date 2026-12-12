"""All number-crunching. Pure pandas, no API calls, easy to unit test."""
import pandas as pd

from .analyzer import slug

# Candidate time buckets from finest to coarsest, with readable labels.
BUCKETS = [("3h", "3-hour"), ("6h", "6-hour"), ("D", "daily"), ("W", "weekly"), ("MS", "monthly")]
MIN_PER_BUCKET = 8   # points with fewer reviews are drawn hollow and never picked as "worst"
MIN_TO_PLOT = 3      # points with fewer reviews than this are hidden (one angry review = -100)


def net_sentiment(scores: pd.Series) -> float:
    """% positive minus % negative, from -100 (all negative) to +100 (all positive)."""
    return round(scores.mean() * 100, 1) if len(scores) else 0.0


def pick_bucket(df: pd.DataFrame) -> tuple[str, str]:
    """Pick the finest time bucket that still has enough reviews per point.

    300 newest reviews of a big app can cover only 2 days, while 'most relevant'
    reviews can span a year, so a fixed 'weekly' chart would often be useless.
    """
    s = df.set_index("date")["score"]
    for freq, label in BUCKETS:
        counts = s.resample(freq).size()
        counts = counts[counts > 0]
        if len(counts) >= 4 and counts.median() >= MIN_PER_BUCKET:
            return freq, label
    return "MS", "monthly"


def trend(df: pd.DataFrame, freq: str) -> pd.DataFrame:
    g = df.set_index("date").resample(freq).agg(net=("score", "mean"), reviews=("score", "size"), stars=("rating", "mean"))
    g = g[g["reviews"] >= MIN_TO_PLOT].copy()
    g["net"] = (g["net"] * 100).round(1)
    g["stars"] = g["stars"].round(2)
    g["reliable"] = g["reviews"] >= MIN_PER_BUCKET
    return g.reset_index().rename(columns={"date": "period"})


def worst_period(df: pd.DataFrame, freq: str) -> dict | None:
    t = trend(df, freq)
    t = t[t["reliable"]]
    if t.empty:
        return None
    row = t.loc[t["net"].idxmin()]
    start = row["period"]
    end = start + pd.tseries.frequencies.to_offset(freq)
    mask = (df["date"] >= start) & (df["date"] < end)
    return {"start": start, "end": end, "net": row["net"], "reviews": int(row["reviews"]),
            "overall_net": net_sentiment(df["score"]), "df": df[mask]}


def period_label(start: pd.Timestamp, end: pd.Timestamp, freq: str) -> str:
    if freq in ("3h", "6h"):
        return f"{start:%d %b %Y, %H:%M}–{end:%H:%M}"
    if freq == "D":
        return f"{start:%d %b %Y}"
    if freq == "W":
        return f"week of {start:%d %b %Y}"
    return f"{start:%B %Y}"


def headline(df: pd.DataFrame) -> dict:
    n = len(df)
    neg = df[df["sentiment"] == "neg"]
    net = net_sentiment(df["score"])
    return {
        "reviews": n,
        "pulse": round((net + 100) / 2),  # 0-100 health score
        "net": net,
        "pct_pos": round((df["sentiment"] == "pos").mean() * 100, 1) if n else 0,
        "pct_neg": round((df["sentiment"] == "neg").mean() * 100, 1) if n else 0,
        "avg_stars": round(df["rating"].mean(), 2) if n else 0,
        "reply_rate": round(neg["replied"].mean() * 100, 1) if len(neg) else 0.0,
    }


def aspect_table(df: pd.DataFrame, aspects: list[str]) -> pd.DataFrame:
    rows = []
    n = len(df)
    for name in aspects:
        key = slug(name)
        vals = df["aspects"].apply(lambda a: a.get(key))
        pos, neg = int((vals == "pos").sum()), int((vals == "neg").sum())
        mentions = pos + neg
        rows.append({
            "aspect": name,
            "mentions": mentions,
            "share": round(mentions / n * 100, 1) if n else 0,
            "positive": pos,
            "negative": neg,
            "net": round((pos - neg) / mentions * 100, 1) if mentions else None,
        })
    return pd.DataFrame(rows)


def aspect_shifts(period_df: pd.DataFrame, full_df: pd.DataFrame, aspects: list[str]) -> list[dict]:
    """Which aspects got complained about more in the bad period than usual."""
    out = []
    for name in aspects:
        key = slug(name)
        def neg_share(d):
            return round((d["aspects"].apply(lambda a: a.get(key)) == "neg").mean() * 100, 1) if len(d) else 0.0
        p, o = neg_share(period_df), neg_share(full_df)
        out.append({"aspect": name, "period_neg_share": p, "overall_neg_share": o, "change": round(p - o, 1)})
    return sorted(out, key=lambda x: x["change"], reverse=True)


def version_table(df: pd.DataFrame, min_reviews: int = 10) -> pd.DataFrame:
    d = df.dropna(subset=["app_version"])
    if d.empty:
        return pd.DataFrame()
    g = d.groupby("app_version").agg(reviews=("score", "size"), net=("score", "mean"),
                                    stars=("rating", "mean"), first_seen=("date", "min"))
    g = g[g["reviews"] >= min_reviews].sort_values("first_seen")
    g["net"] = (g["net"] * 100).round(1)
    g["stars"] = g["stars"].round(2)
    return g.reset_index()
