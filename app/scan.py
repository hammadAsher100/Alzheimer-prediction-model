"""Shared scan selection, including URL persistence and validated uploads."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from PIL import Image
import streamlit as st

from app.settings import DEMO_DIR, DEMO_OPTIONS


@dataclass(frozen=True)
class Scan:
    label: str
    token: str
    demo: str | None = None
    contents: bytes | None = None

    def image(self) -> Image.Image:
        source = DEMO_DIR / f"{self.demo}.jpg" if self.demo else BytesIO(self.contents)
        with Image.open(source) as image:
            return image.copy()


def _demo_scan(key: str) -> Scan:
    return Scan(label=DEMO_OPTIONS[key], token=f"demo:{key}", demo=key)


def _select(scan: Scan | None) -> None:
    current = selected_scan()
    if (scan and scan.token) != (current and current.token):
        st.session_state.pop("scan_results", None)
    st.session_state["selected_scan"] = scan


def selected_scan() -> Scan | None:
    return st.session_state.get("selected_scan")


def sync_sample_link() -> None:
    """Apply valid shared links, restoring the query string after page navigation."""
    sample = st.query_params.get("sample")
    current = selected_scan()
    if sample in DEMO_OPTIONS:
        if not current or current.demo != sample:
            _select(_demo_scan(sample))
    elif current and current.demo:
        st.query_params["sample"] = current.demo
    elif sample is not None:
        del st.query_params["sample"]


def _change_demo(key: str) -> None:
    value = st.session_state[key]
    st.session_state.pop("scan_message", None)
    if value:
        _select(_demo_scan(value))
        st.query_params["sample"] = value
        st.session_state["upload_revision"] = st.session_state.get("upload_revision", 0) + 1
    elif selected_scan() and selected_scan().demo:
        _clear_scan()


def _clear_scan() -> None:
    _select(None)
    st.query_params.pop("sample", None)
    st.session_state.pop("scan_message", None)
    st.session_state["upload_revision"] = st.session_state.get("upload_revision", 0) + 1


def _change_upload(key: str) -> None:
    upload = st.session_state.get(key)
    st.session_state.pop("scan_message", None)
    if upload is None:
        if selected_scan() and not selected_scan().demo:
            _clear_scan()
        return
    contents = upload.getvalue()
    try:
        with Image.open(BytesIO(contents)) as image:
            if image.format not in ("PNG", "JPEG"):
                raise ValueError("Unsupported file type")
            image.load()
    except (OSError, ValueError, Image.DecompressionBombError):
        st.session_state["scan_message"] = "This file could not be opened as a PNG or JPEG. Choose another image."
        return
    _select(Scan(label=Path(upload.name).name, token=sha256(contents).hexdigest(), contents=contents))
    st.query_params.pop("sample", None)


def scan_controls(page_key: str) -> Scan | None:
    scan = selected_scan()
    upload_key = f"{page_key}_upload_{st.session_state.get('upload_revision', 0)}"
    st.file_uploader(
        "Upload an MRI image",
        type=["png", "jpg", "jpeg"],
        key=upload_key,
        on_change=_change_upload,
        args=(upload_key,),
    )
    if message := st.session_state.get("scan_message"):
        st.error(message, icon=":material/error:")
    demo_key = f"{page_key}_demo"
    demos = [key for key in DEMO_OPTIONS if (DEMO_DIR / f"{key}.jpg").is_file()]
    value = scan.demo if scan and scan.demo in demos else None
    if st.session_state.get(demo_key) != value:
        st.session_state[demo_key] = value
    st.pills(
        "Try a demo scan",
        demos,
        format_func=DEMO_OPTIONS.__getitem__,
        key=demo_key,
        on_change=_change_demo,
        args=(demo_key,),
        width="stretch",
    )
    if scan:
        if scan.demo:
            st.caption("Curated training example for demonstration. Excluded from independent evaluation.")
        st.button("Clear scan", key=f"{page_key}_clear", on_click=_clear_scan, icon=":material/close:")
    return scan
