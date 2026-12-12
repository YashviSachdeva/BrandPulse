"""Brand Pulse: AI brand-reputation tracker for Play Store apps.

Run:  streamlit run app.py
"""
import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from pulse import metrics
from pulse.analyzer import DEFAULT_FAST_MODEL, DEFAULT_SMART_MODEL, Analyzer, apply_rating_fallback
from pulse.scraper import SAMPLE_MODES, fetch_reviews, find_app

st.set_page_config(page_title="Brand Pulse", page_icon="📡", layout="wide")

COLORS = ["#60a5fa", "#f472b6"]  # app 1, app 2
POS, NEG = "#4ade80", "#f87171"
DEFAULT_ASPECTS = "Delivery, Pricing, App experience, Customer support, Product quality"


def secret(name: str) -> str:
    try:
        return st.secrets.get(name, "") or os.environ.get(name, "")
    except Exception:  # no secrets.toml file
        return os.environ.get(name, "")


def style(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.12, x=0), hovermode="x unified")
    return fig


# ---------------- sidebar ----------------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key = secret("GROQ_API_KEY")
    if api_key:
        st.success("Groq API key loaded", icon="🔑")
    else:
        api_key = st.text_input("Groq API key", type="password", help="Free at console.groq.com. "
                                "Without a key the app falls back to star ratings (no aspects or AI summaries).")
    count = st.slider("Reviews per app", 100, 600, 300, step=50,
                      help="More reviews = better stats but more API calls (about 1 call per 40 reviews).")
    mode_label = st.selectbox("Review sample", list(SAMPLE_MODES), index=0,
                              help="Newest = a live pulse of the last few days (best for spotting spikes). "
                              "Most relevant = top reviews spread over months (better for app-version trends).")
    aspects_text = st.text_input("Aspects to track", DEFAULT_ASPECTS,
                                 help="Comma-separated. Change these for non-delivery apps, e.g. 'Battery, Sound, Build quality'.")
    with st.expander("Models"):
        fast_model = st.text_input("Labelling model (fast)", DEFAULT_FAST_MODEL)
        smart_model = st.text_input("Summary model (smart)", DEFAULT_SMART_MODEL)
    st.caption("Results are cached on disk, so re-running the same apps costs no API calls.")

aspects = [a.strip() for a in aspects_text.split(",") if a.strip()][:8]

# ---------------- header + inputs ----------------
st.title("📡 Brand Pulse")
st.caption("AI brand-reputation tracker: what people really think about an app, why, and how it's changing.")

c1, c2, c3 = st.columns([3, 3, 1.3])
app1 = c1.text_input("App", "Zepto", placeholder="App name or package id")
app2 = c2.text_input("Compare with (optional)", "Blinkit", placeholder="Leave empty for one app")
c3.write("")
c3.write("")
run = c3.button("Analyse", type="primary", width="stretch")

if run:
    analyzer = Analyzer(api_key, fast_model, smart_model) if api_key else None
    results = {}
    for query in [q for q in (app1, app2) if q.strip()]:
        with st.status(f"Analysing **{query}**…", expanded=True) as status:
            try:
                st.write("🔎 Finding the app on Google Play")
                meta = find_app(query)
                if not meta:
                    status.update(label=f"Couldn't find '{query}' on Google Play", state="error")
                    continue
                st.write(f"📥 Fetching reviews for {meta['title']}")
                df = fetch_reviews(meta["app_id"], count, SAMPLE_MODES[mode_label])
                if df.empty:
                    status.update(label=f"No reviews found for {meta['title']}", state="error")
                    continue
                themes = None
                if analyzer:
                    st.write(f"🧠 Labelling {len(df)} reviews (sentiment + aspects)")
                    bar = st.progress(0.0)
                    df = analyzer.label_reviews(df, aspects, meta["app_id"], progress=bar.progress)
                    st.write("🗣️ Finding top complaints and praises")
                    themes = analyzer.themes(df, meta["title"], meta["app_id"])
                else:
                    df = apply_rating_fallback(df)
                results[meta["app_id"]] = {"meta": meta, "df": df, "themes": themes, "drop": None}
                status.update(label=f"{meta['title']}: done", state="complete", expanded=False)
            except Exception as e:  # show the error instead of crashing the whole page
                status.update(label=f"{query}: {type(e).__name__}: {str(e)[:150]}", state="error", expanded=True)
                st.error(str(e)[:800])
    st.session_state["results"] = results
    st.session_state["aspects"] = aspects
    if analyzer:
        st.toast(f"Used {analyzer.calls} Groq API calls (0 if everything was cached)")

results: dict = st.session_state.get("results", {})
if not results:
    st.info("Enter one or two apps and press **Analyse**. Try Zepto vs Blinkit, Swiggy vs Zomato, or boAt vs Noise.")
    st.stop()

aspects = st.session_state.get("aspects", aspects)
apps = list(results.values())
has_ai = all(a["themes"] is not None for a in apps)
if not has_ai:
    st.warning("No Groq API key: sentiment comes from star ratings, and aspects, themes and explanations are off.")

# ---------------- app cards + headline metrics ----------------
cols = st.columns(len(apps))
for col, app, color in zip(cols, apps, COLORS):
    m, h = app["meta"], metrics.headline(app["df"])
    with col.container(border=True):
        a, b = st.columns([1, 5])
        if m.get("icon"):
            a.image(m["icon"], width=56)
        b.markdown(f"<span style='color:{color};font-size:1.3rem;font-weight:700'>{m['title']}</span><br>"
                   f"<span style='opacity:.7'>{m.get('developer') or ''} · ⭐ {m.get('score') or 0:.1f} store rating"
                   f" · {m.get('installs') or ''} installs</span>", unsafe_allow_html=True)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Pulse /100", h["pulse"], help="Brand health score: 0 = all negative, 100 = all positive")
        k2.metric("Positive", f"{h['pct_pos']}%")
        k3.metric("Negative", f"{h['pct_neg']}%")
        k4.metric("Avg stars", h["avg_stars"], help="In this review sample (store rating includes years of old ratings)")
        st.caption(f"{h['reviews']} reviews analysed · brand replied to {h['reply_rate']}% of negative reviews")

VIEWS = ["📈 Trend", "🧩 Aspects", "🗣️ What people say", "🔍 Why did it drop?", "📦 App versions", "🗂️ Raw data"]
# segmented control (not st.tabs) so the selected view survives reruns, e.g. after clicking "Explain"
view = st.segmented_control("View", VIEWS, default=VIEWS[0], key="view", label_visibility="collapsed") or VIEWS[0]

# ---------------- trend ----------------
all_df = pd.concat([a["df"] for a in apps])
freq, freq_label = metrics.pick_bucket(all_df)
if view == VIEWS[0]:
    st.subheader(f"Net sentiment over time ({freq_label})")
    st.caption("Net sentiment = % positive − % negative. Hollow points have fewer than "
               f"{metrics.MIN_PER_BUCKET} reviews, so treat them with caution. ✖ marks each app's worst period.")
    fig = go.Figure()
    for app, color in zip(apps, COLORS):
        t = metrics.trend(app["df"], freq)
        fig.add_trace(go.Scatter(
            x=t["period"], y=t["net"], name=app["meta"]["title"], mode="lines+markers",
            line=dict(color=color, width=3),
            marker=dict(size=8, color=[color if r else "rgba(0,0,0,0)" for r in t["reliable"]], line=dict(color=color, width=2)),
            customdata=t[["reviews", "stars"]], hovertemplate="%{y:+.0f} net · %{customdata[0]} reviews · %{customdata[1]}★"))
        w = metrics.worst_period(app["df"], freq)
        if w:
            fig.add_trace(go.Scatter(x=[w["start"]], y=[w["net"]], mode="markers", showlegend=False, hoverinfo="skip",
                                     marker=dict(symbol="x", size=16, color=NEG, line=dict(width=2))))
    fig.add_hline(y=0, line_dash="dot", line_color="rgba(255,255,255,.3)")
    fig.update_yaxes(title="Net sentiment", range=[-105, 105])
    st.plotly_chart(style(fig, 420), width="stretch")

# ---------------- aspects ----------------
if view == VIEWS[1]:
    if not has_ai:
        st.info("Add a Groq API key to see aspect-level sentiment.")
    else:
        st.subheader("How people feel about each part of the experience")
        fig = go.Figure()
        tables = []
        for app, color in zip(apps, COLORS):
            at = metrics.aspect_table(app["df"], aspects)
            at["app"] = app["meta"]["title"]
            tables.append(at)
            fig.add_trace(go.Bar(x=at["aspect"], y=at["net"], name=app["meta"]["title"], marker_color=color,
                                 customdata=at[["mentions", "share"]],
                                 hovertemplate="%{y:+.0f} net · %{customdata[0]} mentions (%{customdata[1]}% of reviews)"))
        fig.add_hline(y=0, line_color="rgba(255,255,255,.3)")
        fig.update_layout(barmode="group")
        fig.update_yaxes(title="Net sentiment", range=[-105, 105])
        st.plotly_chart(style(fig), width="stretch")
        st.caption("Net sentiment per aspect = (positive − negative mentions) / all mentions. Hover for how often each aspect comes up.")
        st.dataframe(pd.concat(tables)[["app", "aspect", "mentions", "share", "positive", "negative", "net"]],
                     hide_index=True, width="stretch")

# ---------------- complaints & praises ----------------
def theme_card(t: dict, color: str):
    with st.container(border=True):
        pct = f" · {t['mentions']} of {t['sample_size']} sampled reviews" if t["mentions"] else ""
        st.markdown(f"<span style='color:{color};font-weight:700'>{t['theme']}</span>"
                    f"<span style='opacity:.6;font-size:.85rem'>{pct}</span>", unsafe_allow_html=True)
        st.write(t["detail"])
        if t.get("quote"):
            q = t["quote"] if len(t["quote"]) < 280 else t["quote"][:277] + "…"
            st.caption(f"“{q}” — {t['quote_rating']}★, {t['quote_date']}")

if view == VIEWS[2]:
    if not has_ai:
        st.info("Add a Groq API key to see top complaints and praises.")
    else:
        cols = st.columns(len(apps))
        for col, app in zip(cols, apps):
            with col:
                st.subheader(app["meta"]["title"])
                st.markdown("##### 👎 Top complaints")
                for t in app["themes"]["complaints"]:
                    theme_card(t, NEG)
                st.markdown("##### 👍 Top praises")
                for t in app["themes"]["praises"]:
                    theme_card(t, POS)

# ---------------- why did it drop ----------------
if view == VIEWS[3]:
    names = {a["meta"]["title"]: k for k, a in results.items()}
    pick = st.selectbox("App", list(names)) if len(names) > 1 else next(iter(names))
    app = results[names[pick]]
    w = metrics.worst_period(app["df"], freq)
    if not w:
        st.info("Not enough reviews per period to find a reliable dip. Try more reviews or the 'Mixed' sample.")
    else:
        label = metrics.period_label(w["start"], w["end"], freq)
        st.markdown(f"#### Worst period: {label}")
        a, b, c = st.columns(3)
        a.metric("Net sentiment then", f"{w['net']:+.0f}", delta=f"{w['net'] - w['overall_net']:+.0f} vs overall")
        b.metric("Overall net sentiment", f"{w['overall_net']:+.0f}")
        c.metric("Reviews in period", w["reviews"])
        if has_ai:
            shifts = metrics.aspect_shifts(w["df"], app["df"], aspects)
            sh = pd.DataFrame(shifts)
            fig = go.Figure(go.Bar(x=sh["change"], y=sh["aspect"], orientation="h",
                                   marker_color=[NEG if v > 0 else POS for v in sh["change"]],
                                   hovertemplate="%{x:+.1f} pts vs overall<extra></extra>"))
            fig.update_xaxes(title="Change in % of reviews complaining (period vs overall)")
            fig.update_layout(hovermode="closest")
            st.plotly_chart(style(fig, 260), width="stretch")

            if st.button("🔍 Explain this drop with AI", type="primary"):
                with st.spinner("Reading the negative reviews from that period…"):
                    try:
                        app["drop"] = Analyzer(api_key, fast_model, smart_model).explain_drop(w["df"], pick, label, shifts)
                    except Exception as e:
                        st.error(f"{type(e).__name__}: {str(e)[:300]}")
            if app.get("drop"):
                d = app["drop"]
                st.markdown(f"### {d['headline']}")
                for r in d["reasons"]:
                    with st.container(border=True):
                        st.markdown(f"**{r['reason']}**")
                        if r.get("quote"):
                            st.caption(f"“{r['quote'][:280]}”")
                if d.get("action"):
                    st.success(f"**Recommended action:** {d['action']}")
        else:
            st.info("Add a Groq API key to get an AI explanation of the drop.")
        with st.expander(f"Negative reviews from {label}"):
            st.dataframe(w["df"][w["df"]["sentiment"] == "neg"][["date", "rating", "text"]], hide_index=True, width="stretch")

# ---------------- app versions ----------------
if view == VIEWS[4]:
    st.subheader("Did an app update change how people feel?")
    st.caption("Sentiment by the app version each reviewer was using (versions with 10+ reviews).")
    fig = go.Figure()
    shown = False
    for app, color in zip(apps, COLORS):
        vt = metrics.version_table(app["df"])
        if vt.empty:
            continue
        shown = True
        fig.add_trace(go.Bar(x=vt["app_version"].astype(str), y=vt["net"], name=app["meta"]["title"], marker_color=color,
                             customdata=vt[["reviews", "stars"]],
                             hovertemplate="v%{x}: %{y:+.0f} net · %{customdata[0]} reviews · %{customdata[1]}★<extra></extra>"))
    if shown:
        fig.update_layout(barmode="group", hovermode="closest")
        fig.update_xaxes(title="App version (oldest → newest)", type="category")
        fig.update_yaxes(title="Net sentiment", range=[-105, 105])
        st.plotly_chart(style(fig), width="stretch")
    else:
        st.info("Not enough reviews per app version. Try a bigger sample.")

# ---------------- raw data ----------------
if view == VIEWS[5]:
    raw = pd.concat([a["df"].assign(app=a["meta"]["title"]) for a in apps])
    raw["aspects"] = raw["aspects"].apply(lambda d: ", ".join(f"{k}:{v}" for k, v in d.items()))
    f1, f2 = st.columns(2)
    sent = f1.multiselect("Sentiment", ["pos", "neu", "neg"], default=["pos", "neu", "neg"])
    search = f2.text_input("Search text")
    view = raw[raw["sentiment"].isin(sent)]
    if search:
        view = view[view["text"].str.contains(search, case=False, na=False)]
    cols_shown = ["app", "date", "rating", "sentiment", "aspects", "text", "thumbs_up", "app_version", "replied", "label_source"]
    st.dataframe(view[cols_shown], hide_index=True, width="stretch", height=450)
    st.download_button("⬇️ Download CSV", view[cols_shown].to_csv(index=False).encode("utf-8"),
                       "brand_pulse_reviews.csv", "text/csv")
