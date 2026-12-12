"""View framing, scan preview and shared card typography."""

from __future__ import annotations

from base64 import b64encode
from functools import lru_cache
from html import escape
from io import BytesIO

from PIL import Image
import streamlit as st

from app.scan import Scan
from app.settings import APP_DIR, DEMO_DIR


def image_uri(image: Image.Image, format: str = "PNG") -> str:
    buffer = BytesIO()
    image.save(buffer, format=format)
    return f"data:image/{format.lower()};base64,{b64encode(buffer.getvalue()).decode('ascii')}"


@lru_cache(maxsize=4)
def demo_uri(key: str) -> str:
    source = DEMO_DIR / f"{key}.jpg"
    if not source.is_file():
        return ""
    return f"data:image/jpeg;base64,{b64encode(source.read_bytes()).decode('ascii')}"


def frame(show_scans: bool) -> None:
    ambient = ""
    if show_scans:
        scans = "".join(
            f'<img class="ambient-scan ambient-scan-{depth}" src="{demo_uri(key)}" alt="">'
            for depth, key in enumerate(("non_2", "moderate_2", "verymild_1"), 1)
            if demo_uri(key)
        )
        ambient = f'<div class="lightbox-ambient" aria-hidden="true">{scans}</div>'
    st.html(
        f"<style>{(APP_DIR / 'style.css').read_text(encoding='utf-8')}</style>"
        f"{ambient}"
        '<div class="lightbox-brand"><span class="lightbox-mark" aria-hidden="true"></span>'
        '<span>Radiology Lightbox</span></div>'
        '<footer class="project-note"><span aria-hidden="true"></span>'
        'educational project, not a diagnostic tool</footer>'
    )


def hero(title: str, subtitle: str, detail: str = "") -> None:
    badge = f'<span class="hero-detail">{escape(detail)}</span>' if detail else ""
    st.html(
        f'<header class="lightbox-hero"><div>{badge}<h1>{escape(title)}</h1>'
        f'<p>{escape(subtitle)}</p></div></header>'
    )


def section(title: str, description: str = "") -> None:
    caption = f"<p>{escape(description)}</p>" if description else ""
    st.html(f'<div class="section-heading"><h2>{escape(title)}</h2>{caption}</div>')


def card_heading(title: str, description: str = "") -> None:
    caption = f"<p>{escape(description)}</p>" if description else ""
    st.html(f'<div class="card-heading"><h3>{escape(title)}</h3>{caption}</div>')


def scan_preview(scan: Scan, image: Image.Image) -> None:
    width, height = image.size
    preview = image.copy()
    preview.thumbnail((360, 360))
    uri = image_uri(preview.convert("RGB"), "JPEG")
    st.html(
        f'<figure class="scan-preview"><div class="scan-film">'
        f'<img src="{uri}" alt="Selected MRI scan">'
        '<span class="scan-corners" aria-hidden="true"></span></div>'
        f'<figcaption><span>{escape(scan.label)}</span><span>{width} × {height} px</span></figcaption></figure>'
    )


def empty_lightbox() -> None:
    demo = demo_uri("non_1")
    image = f'<img src="{demo}" alt="" aria-hidden="true">' if demo else ""
    with st.container(border=True, key="empty-lightbox", height="stretch", vertical_alignment="center"):
        st.html(
            '<div class="empty-film"><div class="empty-picture" aria-hidden="true">'
            f'{image}<span class="scan-corners"></span></div>'
            '<div class="empty-copy"><h2>Load a scan to begin</h2>'
            '<p>See stage probabilities and the image regions that contributed to the prediction.</p></div></div>'
        )
        st.info("Choose a demo scan or upload an MRI image.", icon=":material/info:")



