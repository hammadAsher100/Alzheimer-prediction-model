"""Run with ``streamlit run app/app.py`` from the project root."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if sys.path[:1] != [str(ROOT)]:
    # Streamlit prepends app/, where app.py would shadow the package.
    if str(ROOT) in sys.path:
        sys.path.remove(str(ROOT))
    sys.path.insert(0, str(ROOT))

from app.layout import frame
from app.scan import sync_sample_link

st.set_page_config(page_title="Radiology Lightbox", layout="wide", initial_sidebar_state="collapsed")

page_m1 = st.Page("views/model1.py", title="Predict with Model A", default=True)
page_m2 = st.Page("views/model2.py", title="Predict with Model B", url_path="model-2")
page_both = st.Page("views/both.py", title="Predict with Both", url_path="both")
page_compare = st.Page("views/compare.py", title="Compare Models", url_path="compare")
pages = [page_m1, page_m2, page_both, page_compare]
page = st.navigation(pages, position="top")

sync_sample_link()
frame(show_scans=page.url_path != "compare")
# Explicit page links keep Streamlit's overflow menu from hiding the tabs.
for key, labels in (
    ("desktop-nav", [target.title for target in pages]),
    ("mobile-nav", ["Model A", "Model B", "Both", "Compare"]),
):
    with st.container(key=key, horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", gap=None):
        for target, label in zip(pages, labels):
            active = target.url_path == page.url_path
            st.page_link(target, label=f"**{label}**" if active else label, width="content")
page.run()
