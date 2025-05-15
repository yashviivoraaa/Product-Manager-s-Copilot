import streamlit as st

from ui import landing, upload_view
from ml.predict import load_model
from db.schema import init_db

# ─── one-time init ─────────────────────────────────────────
st.set_page_config(page_title="InsightLens", layout="wide")
init_db()
tokenizer, model = load_model()

# ─── persistent page state ────────────────────────────────
if "nav" not in st.session_state:
    st.session_state["nav"] = "Home"          # default page on first load

page = st.session_state["nav"]               # local alias

# ─── router (runs before sidebar is drawn) ────────────────
if page == "Home":
    landing.render()                          # CTA may switch nav + rerun
elif page == "Demo":
    upload_view.render(tokenizer, model)

# ─── sidebar navigation (created last) ────────────────────
# sidebar navigation (widget created last; no index/value → uses existing key)
st.sidebar.radio("Navigate", ["Home", "Demo"], key="nav")

