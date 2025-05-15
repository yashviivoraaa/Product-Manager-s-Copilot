import json
from datetime import datetime

import pandas as pd
import streamlit as st

from db.utils import upsert_prediction
from ml.predict import predict_raw_and_adj, tenure_bucketize

# ───────────────────────── Helpers ─────────────────────────

def parse_features(raw: str) -> list[str]:
    if pd.isna(raw):
        return []
    return [f.strip().lower() for f in raw.split(",") if f.strip()]

def compute_tenure_days(df: pd.DataFrame) -> pd.Series:
    return (
        pd.to_datetime(df["date_reviewed"]) -
        pd.to_datetime(df["date_started_using"])
    ).dt.days.clip(lower=0)

# constant fine-grained bins
BINS   = [0, 30, 90, 180, 365, 99999]
LABELS = ["<30 d", "30-90 d", "90-180 d", "180-365 d", ">1 y"]

# ───────────────────────── Page ────────────────────────────
def render(tokenizer, model):
    st.header("🔎 Analyse Reviews")

    csv    = st.file_uploader("Upload CSV", type=["csv"])
    pasted = st.text_area("…or paste a few reviews (one per line)")

    baseline_map = {"New (<90 d)": 0, "Mid (90-365 d)": 1, "Veteran (>1 y)": 2}
    baseline_lbl = st.selectbox("Baseline tenure to compare against",
                                list(baseline_map.keys()), index=1)
    neutral_bkt  = baseline_map[baseline_lbl]

    # ───────── Run analysis once ─────────
    if st.button("Run Analysis"):
        # -------- load -------------
        if csv is not None:
            df = pd.read_csv(csv)
            if "tenure_days" not in df.columns and {
                    "date_reviewed", "date_started_using"}.issubset(df.columns):
                df["tenure_days"] = compute_tenure_days(df)
        elif pasted.strip():
            df = pd.DataFrame({"review_text": pasted.strip().split("\n")})
            df["tenure_days"] = 180
            df["platform_features_used"] = ""
        else:
            st.warning("Please upload a CSV or paste text.")
            st.stop()

        # -------- buckets ----------
        df["tenure_bucket"] = df["tenure_days"].apply(tenure_bucketize)
        df["viz_bucket"]    = pd.cut(df["tenure_days"], bins=BINS,
                                     labels=LABELS, right=False)

        # -------- model ------------
        raw_p, adj_p = predict_raw_and_adj(
            tokenizer, model,
            df["review_text"].tolist(),
            df["tenure_bucket"].tolist(),
            neutral_bkt=neutral_bkt,
        )
        df["raw_pos"] = raw_p
        df["adj_pos"] = adj_p
        df["sentiment"] = [
            "positive" if p > 0.55 else
            "negative" if p < 0.45 else
            "neutral"  for p in adj_p
        ]

        # -------- persist ----------
        now = datetime.utcnow().isoformat()
        rows = [
            (str(i), json.dumps({}), s, int(b), now)
            for i, s, b in zip(df.index, df["sentiment"], df["tenure_bucket"])
        ]
        upsert_prediction(rows)

        # -------- cache ALL for later reruns ----------
        df["feature_list"] = df["platform_features_used"].apply(parse_features)
        exploded = df.explode("feature_list").dropna(subset=["feature_list"])

        st.session_state["df"]          = df
        st.session_state["exploded_df"] = exploded
        st.session_state["labels"]      = LABELS
        st.session_state["baseline_lbl"] = baseline_lbl
        st.session_state["neutral_bkt"]  = neutral_bkt

    # ───────── Render dashboard from cache ─────────
    if "exploded_df" in st.session_state:
        df        = st.session_state["df"]
        exploded  = st.session_state["exploded_df"]
        labels    = st.session_state["labels"]
        baseline_lbl = st.session_state["baseline_lbl"]

        # ─── Executive guide to the weights ─────────────────────────────────
        st.markdown(
            f"""
        ### How to read the tenure weights  
        * **raw_pos** – predicted probability the review is *positive* **if we pretend every reviewer belongs to the baseline cohort → {baseline_lbl}**  
        * **adj_pos** – predicted probability using the reviewer’s **actual** tenure bucket  
        * **Δ (delta_pct)** = `adj_pos − raw_pos` (shown in percentage-points)  

        | Baseline chosen | Δ &gt; 0 | Δ ≈ 0 | Δ &lt; 0 |
        |-----------------|----------|-------|---------|
        | **New (&lt;90 d)** | Sentiment **improves** as users gain experience | Sentiment unaffected by tenure | Veterans are **less positive** than newcomers |
        | **Mid (90-365 d)** | Veterans &gt; Mid | – | Veterans &lt; Mid |
        | **Veteran (&gt;1 y)** | **Newcomers** are more positive than veterans | – | Newcomers are **less positive** than veterans |

        The model learns these shifts automatically:  
        a tenure embedding vector is added to each review’s representation, and the
        network is trained so that predicted sentiment matches historical ratings
        while allowing the vector to absorb tenure-specific bias.
        """,
            unsafe_allow_html=False,
        )

        # ---- row table ----
        st.subheader("Row-level predictions (adj sentiment)")
        st.dataframe(df[["review_text", "sentiment",
                         "viz_bucket", "raw_pos", "adj_pos"]])

        # ---- component table ----
        st.subheader("Component sentiment: raw vs. tenure-adjusted")
        comp = (exploded.groupby("feature_list")[["raw_pos", "adj_pos"]]
                .mean()
                .sort_values("adj_pos", ascending=False))
        comp["delta_pct"] = (comp["adj_pos"] - comp["raw_pos"]) * 100
        st.dataframe(
            comp.style.format({"raw_pos": "{:.2f}",
                               "adj_pos": "{:.2f}",
                               "delta_pct": "{:+.2f}%"} )
                .background_gradient(cmap="RdYlGn",
                                     subset=["delta_pct"],
                                     vmin=-1, vmax=1)
        )
        st.caption(f"Baseline **{baseline_lbl}**  |  delta = adj − raw")

        # ─── Actionable insights ──────────────────────────────────────────
        st.subheader("📊 Actionable insights")

        avg_drift = comp["delta_pct"].abs().mean()
        st.markdown(f"*Average absolute drift across all features: **{avg_drift:.2f}%***")

        # Split by sign
        pos = comp[comp["delta_pct"] > 0].sort_values("delta_pct", ascending=False)
        neg = comp[comp["delta_pct"] < 0].sort_values("delta_pct")  # most negative first

        def _fmt(row):
            sign = "▲" if row["delta_pct"] > 0 else "▼"
            return f"* **{row.name}** {sign} {row['delta_pct']:+.2f}%"

        if not pos.empty:
            st.markdown("**Features veterans like *more* than the baseline** "
                        "(consider upselling / advanced tutorials):")
            st.markdown("\n".join(_fmt(r) for _, r in pos.head(5).iterrows()))
        else:
            st.info("No features are clearly preferred by higher-tenure users for this baseline.")

        if not neg.empty:
            st.markdown("\n**Features newcomers struggle with** "
                        "(consider onboarding fixes / UX polish):")
            st.markdown("\n".join(_fmt(r) for _, r in neg.head(5).iterrows()))
        else:
            st.info("No features show lower sentiment among newcomers for this baseline.")

        # --- fine-bin bars --------------------------------------------------
        with st.expander("Detailed sentiment by feature & tenure", expanded=False):
            for lbl in labels:
                sub = exploded[exploded["viz_bucket"] == lbl]
                if sub.empty:
                    continue
                pivot = (
                    sub.groupby(["feature_list", "sentiment"]).size()
                    .unstack(fill_value=0)
                    .sort_index()
                )
                st.markdown(f"**{lbl} users**")
                st.bar_chart(pivot)

        # ---- overall chart ----
        st.subheader("Overall sentiment by feature (tenure-adjusted)")
        overall = (exploded.groupby(["feature_list", "sentiment"]).size()
                   .unstack(fill_value=0).sort_index())
        st.bar_chart(overall)

        import matplotlib.pyplot as plt

        # delta_pct already computed in comp_tbl
        delta_sorted = comp["delta_pct"].sort_values()

        fig2, ax2 = plt.subplots(figsize=(8, len(delta_sorted) * 0.25 + 1))
        colors = ["#d62728" if v < 0 else "#2ca02c" for v in delta_sorted]
        ax2.barh(delta_sorted.index, delta_sorted.values, color=colors)
        label_cohort = baseline_lbl.split()[0]  # "New", "Mid", or "Veteran"
        ax2.set_xlabel(f"Δ positive probability (actual – {label_cohort.lower()} baseline) %")
        ax2.set_title("Tenure drift by feature")

        st.pyplot(fig2)

        # ---- zoom-in selector ----
        feature_sel = st.selectbox(
            "Zoom in on a component",
            overall.index.tolist(),
            key="zoom_feature",
        )

        # toggle counts vs. %
        view_mode = st.radio(
            "Display mode",
            ["Counts", "Percent"],
            horizontal=True,
            key="zoom_mode",
        )

        sub = exploded[exploded["feature_list"] == feature_sel]
        zoom = (
            sub.groupby(["viz_bucket", "sentiment"]).size()
            .unstack(fill_value=0)
            .sort_index()
        )

        if view_mode == "Percent":
            zoom = zoom.div(zoom.sum(axis=1), axis=0) * 100
            zoom = zoom.round(1)  # tidy display

        st.markdown(f"#### Sentiment by tenure for **{feature_sel}** ({view_mode.lower()})")
        st.bar_chart(zoom)

