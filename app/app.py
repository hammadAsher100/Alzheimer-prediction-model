"""Run with ``streamlit run app/app.py`` from the project root."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.layout import frame
from app.scan import sync_sample_link

st.set_page_config(page_title="Radiology Lightbox", layout="wide", initial_sidebar_state="collapsed")

page_m1 = st.Page("views/model1.py", title="Predict with Model 1", default=True)
page_m2 = st.Page("views/model2.py", title="Predict with Model 2", url_path="model-2")
page_both = st.Page("views/both.py", title="Predict with Both", url_path="both")
page_compare = st.Page("views/compare.py", title="Compare Models", url_path="compare")
page = st.navigation([page_m1, page_m2, page_both, page_compare], position="top")

sync_sample_link()
frame(show_scans=page.url_path != "compare")
with st.container(key="mobile-nav", horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", gap=None):
    for target, label in zip((page_m1, page_m2, page_both, page_compare), ("Model 1", "Model 2", "Both", "Compare")):
        st.page_link(target, label=label, width="content")
page.run()

