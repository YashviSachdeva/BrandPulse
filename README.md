# 📡 Brand Pulse

**AI brand-reputation tracker for any Android app.** Enter one or two apps (e.g. Zepto vs Blinkit) and Brand Pulse pulls their latest Google Play reviews, uses an LLM to label every review's sentiment and the aspects it mentions, and shows:

- **Pulse score** (0–100 brand health), % positive / negative, and how often the brand replies to negative reviews
- **Sentiment over time**, with time buckets chosen automatically (3-hour → monthly) based on how the reviews are spread
- **Aspect sentiment**: delivery vs pricing vs app experience vs support vs quality, compared side by side
- **Top complaints & praises**, grouped into themes, each with a real quote
- **"Why did it drop?"**: finds the worst period, measures which aspects spiked, and asks the AI to explain the cause with evidence
- **App versions**: which update made people happier or angrier
- **Raw data explorer** with search, filters and CSV export

Handles English, Hindi and Hinglish reviews.

![Overview: Pulse scores and sentiment trend](screenshots/overview.png)

![Top complaints and praises with real review quotes](screenshots/themes.png)

![Why did sentiment drop?](screenshots/why-drop.png)

![Aspect-level sentiment comparison](screenshots/aspects.png)

## Quick start

```bash
# 1. Install (Python 3.10+)
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Add your free Groq API key (get one at https://console.groq.com/keys)
cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# then open .streamlit/secrets.toml and paste your key

# 3. Run
streamlit run app.py
```

No key? The app still runs: sentiment falls back to star ratings, and the AI features (aspects, themes, explanations) are switched off. You can also paste a key in the sidebar.

## Deploy (free, gives you a public link)

1. Push this folder to a GitHub repo (`secrets.toml` and `.cache/` are already in `.gitignore`, so your key stays private).
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app** → pick the repo → main file `app.py`.
3. In **Advanced settings → Secrets**, paste: `GROQ_API_KEY = "gsk_..."`
4. Deploy. Tip: run your demo apps once after deploying so the results are cached before you show anyone.

## How it works

```
Google Play ──► scraper.py ──► analyzer.py (Groq) ──► metrics.py ──► app.py (Streamlit + Plotly)
  reviews        clean +         label sentiment       trends, aspects,    dashboard
                 cache           + aspects (batched),  worst period,
                                 themes, explanations  versions
```

| File | What it does |
|---|---|
| `pulse/scraper.py` | Finds the app and fetches reviews with `google-play-scraper` (no API key needed). Cached per day. |
| `pulse/analyzer.py` | All LLM calls. Labels reviews in batches of 40 with a fast model; writes themes and explanations with a bigger model. |
| `pulse/metrics.py` | Pure pandas: net sentiment, adaptive time buckets, worst period, aspect shifts, version table. |
| `pulse/cache.py` | JSON disk cache so re-runs cost zero API calls. |
| `app.py` | The Streamlit dashboard. |

### Design decisions (good interview talking points)

- **Batching:** 300 reviews take ~8 API calls instead of 300. That matters because Groq's free tier caps requests per day.
- **Two models:** a small fast model for high-volume labelling, a bigger one for the few calls that need reasoning (themes, explanations).
- **Strict JSON + validation:** the model must return JSON. Reviews it skips get one retry, then fall back to star ratings, so a bad response never breaks the dashboard (the Raw data view shows which source labelled each review).
- **No hallucinated quotes:** the LLM returns review *IDs*, and the app shows the real review text, so every quote on screen is genuine.
- **Adaptive time buckets:** the 300 newest reviews of a big app may cover only 2 days, while "most relevant" reviews span a year. The app picks the finest bucket that still has 8+ reviews per point, and hides points with fewer than 3 reviews (one angry review would read as -100).
- **Net sentiment** = % positive − % negative (−100 to +100). Pulse score rescales it to 0–100.
- **Data-backed explanations:** before asking the AI why sentiment dropped, the app measures which aspects were complained about more in that period than usual, and passes those numbers to the model.

## API usage & limits

Roughly 1 call per 40 reviews + 1 themes call per app + 1 call per "Explain" click. Comparing two apps at 300 reviews each ≈ 18 calls the first time, 0 when cached. Groq's free-tier limits change, so check your current limits on the **Limits** page in the Groq console. If you hit them, lower "Reviews per app" or switch models in the sidebar (any Groq chat model that supports JSON mode works). Defaults are `openai/gpt-oss-20b` (labelling) and `openai/gpt-oss-120b` (summaries). Groq retires models from time to time; if you see a `NotFoundError` / `model_not_found`, pick a current model from console.groq.com/docs/models and paste its ID in the sidebar.

## Ideas for v2

- More sources: Reddit, YouTube comments, news
- Crisis alerts (Telegram/email) when negative mentions spike
- Fake/spam review detection
- "Chat with the reviews" (RAG)
- Weekly PDF report
