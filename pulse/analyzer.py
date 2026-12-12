"""LLM analysis with Groq.

Design choices worth knowing for interviews:
- Reviews are labelled in BATCHES (default 40 per call), not one call per review.
  300 reviews = ~8 calls instead of 300, which matters on a free tier with daily caps.
- A small fast model labels reviews; a bigger model writes the summaries
  (few calls, needs better reasoning).
- The model returns strict JSON, which we validate. Anything missing gets one retry,
  then falls back to the star rating so the dashboard never breaks.
- Quotes are never written by the LLM. It returns review IDs and we show the real text,
  so every quote on screen is a genuine review (no hallucinated quotes).
"""
import json
import re
from typing import Callable

import pandas as pd
from groq import Groq

from . import cache

# Groq retired the Llama 3.x models in Aug 2026; these are its recommended replacements.
DEFAULT_FAST_MODEL = "openai/gpt-oss-20b"
DEFAULT_SMART_MODEL = "openai/gpt-oss-120b"
SENTIMENT_SCORE = {"pos": 1, "neu": 0, "neg": -1}
MAX_CHARS = 400  # long reviews are trimmed to save tokens


def slug(aspect: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", aspect.lower()).strip("_")


def parse_json(text: str) -> dict:
    """Parse model output, tolerating stray text around the JSON object."""
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        match = re.search(r"\{.*\}", text or "", re.S)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass
    return {}


def rating_sentiment(rating: int) -> str:
    return "pos" if rating >= 4 else "neg" if rating <= 2 else "neu"


def apply_rating_fallback(df: pd.DataFrame) -> pd.DataFrame:
    """Used when there's no API key: sentiment from stars, no aspects."""
    df = df.copy()
    df["sentiment"] = df["rating"].apply(rating_sentiment)
    df["aspects"] = [{} for _ in range(len(df))]
    df["label_source"] = "stars"
    df["score"] = df["sentiment"].map(SENTIMENT_SCORE)
    return df


class Analyzer:
    def __init__(self, api_key: str, fast_model: str = DEFAULT_FAST_MODEL,
                 smart_model: str = DEFAULT_SMART_MODEL, batch_size: int = 40):
        self.client = Groq(api_key=api_key, max_retries=4)  # SDK backs off on 429 rate limits
        self.fast_model = fast_model
        self.smart_model = smart_model
        self.batch_size = batch_size
        self.calls = 0  # shown in the UI so you can see API usage

    # ---------- low level ----------
    def _chat_json(self, model: str, system: str, user: str, max_tokens: int = 3000) -> dict:
        self.calls += 1
        extra = {}
        if "gpt-oss" in model:
            # GPT-OSS models "think" before answering and the thinking counts toward max_tokens.
            # Low effort is plenty for labelling and keeps calls fast; extra room avoids cut-off JSON.
            extra = {"reasoning_effort": "low"}
            max_tokens += 4000
        resp = self.client.chat.completions.create(
            model=model,
            temperature=0,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            extra_body=extra or None,
        )
        return parse_json(resp.choices[0].message.content)

    # ---------- 1. label every review ----------
    def _label_batch(self, batch: list[tuple[int, str]], aspect_keys: list[str]) -> dict[int, dict]:
        system = (
            "You label app-store reviews for a brand reputation dashboard. "
            "Reviews may be in English, Hindi or Hinglish. Judge the meaning, not just the words. "
            "Reply with JSON only."
        )
        lines = "\n".join(f"[{i}] {text[:MAX_CHARS]}" for i, text in batch)
        user = (
            f"Aspects: {', '.join(aspect_keys)}\n\n"
            "For EVERY review return an object: "
            '{"i": <id>, "s": "pos" | "neg" | "neu", "a": {"<aspect>": "pos" | "neg"}}\n'
            '"s" is the overall sentiment. In "a" include only aspects the review clearly talks about '
            "(use the exact aspect names above); use {} if none.\n"
            'Return {"results": [ ... ]} with one entry per review id.\n\n'
            f"Reviews:\n{lines}"
        )
        data = self._chat_json(self.fast_model, system, user)
        out = {}
        for item in data.get("results", []):
            try:
                i = int(item["i"])
            except (KeyError, TypeError, ValueError):
                continue
            s = item.get("s") if item.get("s") in SENTIMENT_SCORE else None
            if s is None:
                continue
            aspects = {k: v for k, v in (item.get("a") or {}).items() if k in aspect_keys and v in ("pos", "neg")}
            out[i] = {"s": s, "a": aspects}
        return out

    def label_reviews(self, df: pd.DataFrame, aspects: list[str], app_id: str,
                      progress: Callable[[float], None] | None = None) -> pd.DataFrame:
        aspect_keys = [slug(a) for a in aspects]
        cache_key = f"{app_id}|{','.join(aspect_keys)}|{self.fast_model}"
        labels: dict = cache.load("labels", cache_key) or {}

        todo = [(idx, row.review_id, row.text) for idx, row in enumerate(df.itertuples()) if row.review_id not in labels]
        batches = [todo[i:i + self.batch_size] for i in range(0, len(todo), self.batch_size)]
        for n, batch in enumerate(batches, start=1):
            local = [(j, text) for j, (_, _, text) in enumerate(batch)]
            got = self._label_batch(local, aspect_keys)
            missing = [(j, t) for j, t in local if j not in got]
            if missing:  # one retry for anything the model skipped
                got.update(self._label_batch(missing, aspect_keys))
            for j, (_, review_id, _) in enumerate(batch):
                if j in got:
                    labels[review_id] = got[j]
            cache.save("labels", cache_key, labels)
            if progress:
                progress(n / len(batches))

        df = df.copy()
        sentiments, aspect_col, source = [], [], []
        for row in df.itertuples():
            lab = labels.get(row.review_id)
            if lab:
                sentiments.append(lab["s"])
                aspect_col.append(lab["a"])
                source.append("ai")
            else:  # model never labelled it: fall back to stars
                sentiments.append(rating_sentiment(row.rating))
                aspect_col.append({})
                source.append("stars")
        df["sentiment"] = sentiments
        df["aspects"] = aspect_col
        df["label_source"] = source
        df["score"] = df["sentiment"].map(SENTIMENT_SCORE)
        return df

    # ---------- 2. top complaints and praises ----------
    @staticmethod
    def _sample(df: pd.DataFrame, sentiment: str, n: int = 60) -> pd.DataFrame:
        sub = df[df["sentiment"] == sentiment].copy()
        sub["_len"] = sub["text"].str.len()
        # most upvoted first, then longest (more detail)
        return sub.sort_values(["thumbs_up", "_len"], ascending=False).head(n)

    def themes(self, df: pd.DataFrame, app_title: str, app_id: str) -> dict:
        neg, pos = self._sample(df, "neg"), self._sample(df, "pos")
        cache_key = f"{app_id}|{self.smart_model}|" + ",".join(sorted(neg.review_id)) + "|" + ",".join(sorted(pos.review_id))
        cached = cache.load("themes", cache_key)
        if cached:
            return cached

        id_map = {}
        def block(sub, prefix):
            lines = []
            for k, row in enumerate(sub.itertuples()):
                rid = f"{prefix}{k}"
                id_map[rid] = row.review_id
                lines.append(f"[{rid}] {row.text[:MAX_CHARS]}")
            return "\n".join(lines) or "(none)"

        system = "You are a brand analyst. Find recurring themes in customer reviews. Reply with JSON only."
        user = (
            f"App: {app_title}\n\n"
            "Group the NEGATIVE reviews into up to 5 complaint themes and the POSITIVE reviews into up to 5 praise themes, "
            "most common first. For each theme give a short title (max 5 words), a one-sentence explanation, "
            "the ids of ALL reviews that fit it, and the single id that best represents it.\n"
            'Return {"complaints": [{"theme": str, "detail": str, "ids": [str], "quote_id": str}], '
            '"praises": [same shape]}\n\n'
            f"NEGATIVE reviews:\n{block(neg, 'n')}\n\nPOSITIVE reviews:\n{block(pos, 'p')}"
        )
        data = self._chat_json(self.smart_model, system, user, max_tokens=2500)
        text_by_id = df.set_index("review_id")[["text", "rating", "date"]].to_dict("index")

        def clean(items, sample_size):
            out = []
            for t in items or []:
                ids = [i for i in t.get("ids", []) if i in id_map]
                qid = t.get("quote_id") if t.get("quote_id") in id_map else (ids[0] if ids else None)
                quote = text_by_id.get(id_map[qid]) if qid else None
                out.append({
                    "theme": str(t.get("theme", "")).strip(),
                    "detail": str(t.get("detail", "")).strip(),
                    "mentions": len(set(ids)),
                    "sample_size": sample_size,
                    "quote": quote["text"] if quote else None,
                    "quote_rating": int(quote["rating"]) if quote else None,
                    "quote_date": str(quote["date"])[:10] if quote else None,
                })
            return sorted(out, key=lambda x: x["mentions"], reverse=True)

        result = {"complaints": clean(data.get("complaints"), len(neg)), "praises": clean(data.get("praises"), len(pos))}
        cache.save("themes", cache_key, result)
        return result

    # ---------- 3. why did sentiment drop? ----------
    def explain_drop(self, period_df: pd.DataFrame, app_title: str, period_label: str,
                     aspect_shifts: list[dict]) -> dict:
        neg = self._sample(period_df, "neg", n=50)
        cache_key = f"{app_title}|{period_label}|{self.smart_model}|" + ",".join(sorted(neg.review_id))
        cached = cache.load("drops", cache_key)
        if cached:
            return cached

        id_map = {f"r{k}": row.review_id for k, row in enumerate(neg.itertuples())}
        lines = "\n".join(f"[r{k}] {row.text[:MAX_CHARS]}" for k, row in enumerate(neg.itertuples()))
        shifts = "\n".join(f"- {s['aspect']}: negative mentions {s['period_neg_share']}% of reviews in this period vs {s['overall_neg_share']}% overall" for s in aspect_shifts) or "- (no aspect data)"
        system = "You are a brand analyst explaining a dip in customer sentiment. Be specific and concrete. Reply with JSON only."
        user = (
            f"App: {app_title}\nPeriod with the lowest sentiment: {period_label}\n\n"
            f"Measured aspect changes:\n{shifts}\n\n"
            f"Negative reviews from that period:\n{lines}\n\n"
            "Explain what caused the drop. Give a one-sentence headline and 2-4 specific reasons, "
            "each backed by the id of one review that shows it, plus one recommended action for the brand.\n"
            'Return {"headline": str, "reasons": [{"reason": str, "evidence_id": str}], "action": str}'
        )
        data = self._chat_json(self.smart_model, system, user, max_tokens=1200)
        text_by_id = period_df.set_index("review_id")["text"].to_dict()
        reasons = []
        for r in data.get("reasons", []) or []:
            rid = id_map.get(r.get("evidence_id"))
            reasons.append({"reason": str(r.get("reason", "")).strip(), "quote": text_by_id.get(rid) if rid else None})
        result = {"headline": str(data.get("headline", "")).strip(), "reasons": reasons, "action": str(data.get("action", "")).strip()}
        cache.save("drops", cache_key, result)
        return result
