"""Top navigation bar component with responsive drawer toggle and status pill."""

from __future__ import annotations

from typing import Any

from nicegui import ui

from config import APP_NAME
from components.metric_cards import render_mode_badge
from state import get_session, model_loader


def render_navbar(drawer: Any, page_title: str, current_path: str) -> None:
    """Render top header bar with mobile drawer toggle, breadcrumb, and quick classify CTA."""
    has_real_model = model_loader.has_any_real_model()
    model_status = (
        model_loader.get_active_model_summary()
        if has_real_model
        else "MODEL UNAVAILABLE"
    )
    if has_real_model:
        model_status = model_loader.get_active_model_summary(
            get_session().selected_model_key
        )

    with ui.row().classes("items-center justify-between w-full px-4 py-2.5 no-wrap"):
        with ui.row().classes("items-center gap-3"):
            ui.button(icon="menu", on_click=drawer.toggle).props(
                "flat round dense color=grey-4"
            ).tooltip("Toggle Navigation")
            with ui.row().classes("items-center gap-2"):
                ui.label(APP_NAME).classes("text-sm font-semibold text-cyan-400 hidden sm:inline")
                ui.label("/").classes("text-slate-600 hidden sm:inline")
                ui.label(page_title).classes("text-sm sm:text-base font-semibold text-slate-100")

        with ui.row().classes("items-center gap-3"):
            render_mode_badge(
                is_live=has_real_model,
                label_override=model_status,
            )
            if current_path != "/classification":
                ui.button(
                    "New Analysis",
                    icon="add_photo_alternate",
                    on_click=lambda: ui.navigate.to("/classification"),
                ).props("unelevated no-caps size=sm").style(
                    "background: linear-gradient(135deg, #2563eb, #06b6d4); color: white; border-radius: 8px;"
                )
