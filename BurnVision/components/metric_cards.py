"""Reusable metric cards, status badges, and medical disclaimer banners."""

from __future__ import annotations

from nicegui import ui

from config import MEDICAL_DISCLAIMER


def render_kpi_card(
    title: str,
    value: str,
    subtitle: str,
    icon: str,
    accent_color: str = "#38bdf8",
    badge_text: str | None = None,
) -> None:
    """Render a clean medical dashboard KPI card with icon and optional status pill."""
    with ui.card().classes("bv-card bv-card-interactive p-5 w-full"):
        with ui.row().classes("items-start justify-between w-full no-wrap gap-3"):
            with ui.column().classes("gap-1"):
                ui.label(title).classes("text-xs uppercase tracking-wider text-slate-400 font-semibold")
                ui.label(value).classes("text-3xl font-bold text-slate-100 bv-kpi-value mt-1")
                ui.label(subtitle).classes("text-xs text-slate-400 mt-1")
            with ui.column().classes("items-end gap-2"):
                with ui.element("div").style(
                    f"background: {accent_color}1f; border: 1px solid {accent_color}44; "
                    "border-radius: 10px; padding: 9px;"
                ):
                    ui.icon(icon).style(f"color: {accent_color}; font-size: 1.35rem;")
                if badge_text:
                    ui.label(badge_text).classes("bv-badge-demo")


def render_mode_badge(is_demo: bool, label_override: str | None = None) -> None:
    """Render a clear DEMO MODE or LIVE MODEL pill badge."""
    if is_demo:
        ui.label(label_override or "DEMO MODE").classes("bv-badge-demo")
    else:
        ui.label(label_override or "LIVE MODEL").classes("bv-badge-live")


def render_medical_disclaimer(compact: bool = False) -> None:
    """Render the mandatory academic & clinical disclaimer banner."""
    pad = "p-3" if compact else "p-4"
    with ui.element("div").classes(f"bv-disclaimer w-full {pad}"):
        with ui.row().classes("items-start gap-3 no-wrap"):
            ui.icon("health_and_safety").classes("text-amber-400 text-xl mt-0.5 shrink-0")
            with ui.column().classes("gap-0.5"):
                ui.label("Clinical & Academic Disclaimer").classes(
                    "text-xs font-bold uppercase tracking-wider text-amber-300"
                )
                ui.label(MEDICAL_DISCLAIMER).classes("text-xs text-slate-300 leading-relaxed")


def render_page_header(
    title: str,
    subtitle: str,
    icon: str,
    is_demo: bool = True,
    badge_text: str | None = None,
) -> None:
    """Render a consistent top section header inside every page."""
    with ui.row().classes("items-center justify-between w-full flex-wrap gap-4 mb-5"):
        with ui.row().classes("items-center gap-3"):
            with ui.element("div").style(
                "background: linear-gradient(135deg, rgba(59,130,246,0.22), rgba(6,182,212,0.18));"
                "border: 1px solid rgba(56,189,248,0.32); border-radius: 12px; padding: 10px;"
            ):
                ui.icon(icon).classes("text-sky-400 text-2xl")
            with ui.column().classes("gap-0.5"):
                ui.label(title).classes("text-2xl font-bold text-slate-100 tracking-tight")
                ui.label(subtitle).classes("text-sm text-slate-400")
        render_mode_badge(is_demo=is_demo, label_override=badge_text)
