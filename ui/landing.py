import streamlit as st
from pathlib import Path

STYLE_PATH = Path(__file__).parent.parent / "assets/style.css"


def inject_css():
    with open(STYLE_PATH) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


def render():
    inject_css()

    # ---------- Hero section ----------
    st.markdown(
        """
        <div class="hero">
          <img src="https://via.placeholder.com/120" alt="Logo" />
          <h1>InsightLens</h1>
          <p>Turn raw user reviews into tenure-adjusted, feature-level insights — instantly.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------- Call-to-action button ----------
    def _safe_rerun():
        """Rerun the app even if experimental_rerun is missing."""
        if hasattr(st, "experimental_rerun"):
            st.experimental_rerun()
        else:  # fallback for older or stripped-down builds
            import streamlit.runtime.scriptrunner as _r
            ctx = _r.get_script_run_ctx()
            raise _r.RerunException(_r.RerunData(ctx.session_id, None))

    if st.button("🎬 Try the Demo", key="cta_demo"):
        st.session_state["nav"] = "Demo"  # matches sidebar radio
        _safe_rerun()

    # ---------- Why section ----------
    st.subheader("Why InsightLens?")
    st.markdown(
        """* Cut analysis time by **90 %**
* Surface hidden pain points new users feel
* Prioritise roadmap with data-backed confidence"""
    )

    # ---------- Features ----------
    st.subheader("Key Features")
    cols = st.columns(3)
    feats = [
        ("Aspect Detection", "Pinpoint exactly which product areas users mention."),
        ("Tenure Debiasing", "See how feedback shifts for newcomers vs veterans."),
        ("Priority Heat-map", "Instantly spot highest-impact fixes."),
    ]
    for col, (title, desc) in zip(cols, feats):
        with col:
            st.markdown(
                f"<div class='feature-card'><h4>{title}</h4><p>{desc}</p></div>",
                unsafe_allow_html=True,
            )

    # ---------- Contact form ----------
    st.header("Get in Touch")
    with st.form("contact"):
        st.text_input("Name")
        st.text_input("Email")
        st.text_area("Message")
        if st.form_submit_button("Send"):
            st.success("Thanks! We'll reply shortly.")
