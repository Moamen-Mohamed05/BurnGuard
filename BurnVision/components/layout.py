"""Shared application shell layout wrapping every BurnVision page."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from nicegui import ui

from components.navbar import render_navbar
from components.sidebar import render_sidebar
from config import ASSETS_DIR


@contextmanager
def page_layout(page_title: str, current_path: str) -> Iterator[None]:
    """Apply dark theme, custom CSS, persistent sidebar, and top navbar around page content."""
    ui.dark_mode(True)

    css_path = Path(ASSETS_DIR) / "styles.css"
    if css_path.exists():
        ui.add_head_html(f"<style>{css_path.read_text(encoding='utf-8')}</style>")

    with ui.left_drawer(value=True, fixed=True).classes("bv-sidebar w-64") as drawer:
        render_sidebar(current_path=current_path)

    with ui.header(elevated=False).classes("bv-header"):
        render_navbar(drawer=drawer, page_title=page_title, current_path=current_path)

    with ui.column().classes("bv-page-backdrop w-full px-4 sm:px-7 py-6 items-center"):
        with ui.column().classes("w-full max-w-7xl gap-5"):
            yield
