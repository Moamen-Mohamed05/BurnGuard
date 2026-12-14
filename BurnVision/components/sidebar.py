"""Persistent navigation sidebar component for BurnVision."""

from __future__ import annotations

from pathlib import Path

from nicegui import ui

from config import APP_NAME, APP_SUBTITLE, APP_VERSION, ASSETS_DIR, NAV_ITEMS
from state import get_session, model_loader


def render_sidebar(current_path: str) -> None:
    """Render sidebar branding, navigation links, and ML integration status card."""
    logo_path = Path(ASSETS_DIR) / "logo.png"

    with ui.column().classes("w-full h-full justify-between py-4 px-2"):
        with ui.column().classes("w-full gap-1"):
            # Brand header
            with ui.row().classes("items-center gap-3 px-3 pb-4 mb-2 border-b border-slate-800/80"):
                if logo_path.exists():
                    ui.image(str(logo_path)).classes("w-10 h-10 rounded-xl shadow-md")
                else:
                    with ui.element("div").style(
                        "background: linear-gradient(135deg, #2563eb, #06b6d4);"
                        "border-radius: 10px; padding: 8px;"
                    ):
                        ui.icon("local_fire_department").classes("text-white text-xl")
                with ui.column().classes("gap-0"):
                    ui.label(APP_NAME).classes("text-lg font-bold text-slate-100 leading-tight")
                    ui.label(APP_SUBTITLE).classes("text-[11px] text-cyan-400 font-medium")

            ui.label("NAVIGATION").classes(
                "text-[11px] font-semibold tracking-widest text-slate-500 px-3 pt-1 pb-1"
            )

            for item in NAV_ITEMS:
                is_active = current_path == item["path"]
                classes = "bv-nav-item bv-nav-item-active w-full" if is_active else "bv-nav-item w-full"
                with ui.link(target=item["path"]).classes(classes):
                    with ui.row().classes("items-center gap-3 no-wrap"):
                        ui.icon(item["icon"]).classes(
                            "text-lg " + ("text-cyan-300" if is_active else "text-slate-400")
                        )
                        ui.label(item["label"]).classes("text-sm")

        # Bottom integration status card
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
        with ui.card().classes("bv-card p-3 mx-2 mt-4"):
            with ui.row().classes("items-center justify-between w-full"):
                ui.label("Active Model").classes("text-xs font-semibold text-slate-300")
                ui.label("LIVE" if has_real_model else "UNAVAILABLE").classes(
                    "bv-badge-live" if has_real_model else "bv-badge-demo"
                )
            ui.label(
                model_status
                if has_real_model
                else "Add a valid trained bundle at models/burn_model_bundle.joblib."
            ).classes("text-[11px] text-slate-400 mt-1.5 leading-snug")
            ui.label(f"v{APP_VERSION} • CV + trained ML").classes(
                "text-[10px] text-slate-500 mt-2"
            )
