"""Overview Dashboard page for BurnVision."""

from __future__ import annotations

from pathlib import Path

from nicegui import ui

from components.charts import (
    build_burn_distribution_chart,
    build_feature_importance_chart,
)
from components.layout import page_layout
from components.metric_cards import (
    render_kpi_card,
    render_page_header,
)
from config import APP_NAME, ASSETS_DIR, BURN_CLASSES
from services.sample_data import get_model_evaluation_data
from state import get_session, model_loader


def register() -> None:
    """Register the Overview Dashboard route at `/`."""

    @ui.page("/")
    def dashboard_page() -> None:
        session = get_session()
        has_real_model = model_loader.has_any_real_model()
        eval_data = get_model_evaluation_data(model_loader)
        best_key = eval_data.get("best_model_key", model_loader.get_best_model_key())
        model_data = eval_data.get("models", {}).get(best_key)

        # Compute class distribution from live predictions in this browser session.
        counts: dict[str, int] = {cls_name: 0 for cls_name in BURN_CLASSES}
        for row in session.history:
            pred = row.get("prediction", "")
            if pred in counts:
                counts[pred] += 1

        total_analyzed = session.user_analyses_count

        with page_layout(page_title="Overview Dashboard", current_path="/"):
            render_page_header(
                title="Clinical Burn Assessment Overview",
                subtitle="Interpretable Digital Image Processing & Classical Machine Learning Workspace",
                icon="dashboard",
                is_live=has_real_model,
                badge_text=(
                    model_loader.get_active_model_summary()
                    if has_real_model
                    else "MODEL UNAVAILABLE"
                ),
            )

            # Hero Project Introduction Card
            with ui.card().classes("bv-card-accent p-6 w-full"):
                with ui.row().classes("items-center justify-between w-full flex-wrap gap-5"):
                    with ui.row().classes("items-center gap-4 flex-1 min-w-[260px]"):
                        logo_path = Path(ASSETS_DIR) / "logo.png"
                        if logo_path.exists():
                            ui.image(str(logo_path)).classes("w-16 h-16 rounded-2xl shadow-lg shrink-0")
                        with ui.column().classes("gap-1"):
                            with ui.row().classes("items-center gap-2"):
                                ui.label(APP_NAME).classes("text-2xl font-bold text-slate-100")
                                ui.label("v1.0 • DIP + ML").classes("bv-badge-info")
                            ui.label(
                                "Lightweight, explainable skin burn severity classification across "
                                "First-, Second-, and Third-degree categories using a 12-stage OpenCV "
                                "processing pipeline, 46 base descriptors, and 107 engineered model inputs."
                            ).classes("text-sm text-slate-300 max-w-2xl leading-relaxed")

                    with ui.row().classes("gap-3 flex-wrap"):
                        ui.button(
                            "Start New Analysis",
                            icon="biotech",
                            on_click=lambda: ui.navigate.to("/classification"),
                        ).props("unelevated no-caps").style(
                            "background: linear-gradient(135deg, #2563eb, #06b6d4); "
                            "color: white; border-radius: 10px; padding: 8px 18px; font-weight: 600;"
                        )
                        ui.button(
                            "Inspect DIP Pipeline",
                            icon="tune",
                            on_click=lambda: ui.navigate.to("/processing"),
                        ).props("outline no-caps color=cyan-4").style("border-radius: 10px;")

            # KPI Metrics Grid
            with ui.grid(columns=4).classes("w-full gap-4 grid-cols-1 sm:grid-cols-2 lg:grid-cols-4"):
                render_kpi_card(
                    title="Validation Accuracy",
                    value=f"{model_data['eval_accuracy']:.2%}" if model_data else "—",
                    subtitle="Benchmark evaluation score",
                    icon="verified",
                    accent_color="#38bdf8",
                )
                render_kpi_card(
                    title="Macro F1",
                    value=f"{model_data['macro_f1']:.2f}" if model_data else "—",
                    subtitle="Benchmark class average",
                    icon="analytics",
                    accent_color="#10b981",
                )
                render_kpi_card(
                    title="Weighted F1",
                    value=f"{model_data['weighted_f1']:.2%}" if model_data else "—",
                    subtitle="Benchmark support-weighted score",
                    icon="insights",
                    accent_color="#06b6d4",
                )
                render_kpi_card(
                    title="Images Analyzed",
                    value=str(total_analyzed),
                    subtitle="Live predictions in this browser session",
                    icon="collections",
                    accent_color="#f59e0b",
                )

            # Main Two-Column Row: Distribution Chart + Model Performance Summary
            with ui.grid(columns=12).classes("w-full gap-5 grid-cols-1 lg:grid-cols-12"):
                with ui.card().classes("bv-card p-5 lg:col-span-5 w-full"):
                    with ui.row().classes("items-center justify-between w-full mb-2"):
                        ui.label("Classification Breakdown").classes("text-base font-semibold text-slate-100")
                        ui.label(f"{total_analyzed} live predictions").classes("bv-badge-live")
                    if total_analyzed:
                        fig = build_burn_distribution_chart(counts=counts)
                        ui.plotly(fig).classes("w-full")
                    else:
                        ui.label("No live predictions in this session yet.").classes(
                            "text-sm text-slate-400 py-12 text-center w-full"
                        )

                with ui.card().classes("bv-card p-5 lg:col-span-7 w-full"):
                    with ui.row().classes("items-center justify-between w-full mb-3"):
                        with ui.column().classes("gap-0.5"):
                            ui.label("Model Performance Summary").classes("text-base font-semibold text-slate-100")
                            ui.label(
                                "Live benchmark results for all trained classifiers"
                            ).classes("text-xs text-slate-400")
                        with ui.row().classes("items-center gap-2"):
                            if model_data:
                                ui.label(model_data["display_name"]).classes("bv-badge-live")
                            ui.button(
                                "Model Evaluation",
                                icon="arrow_forward",
                                on_click=lambda: ui.navigate.to("/models"),
                            ).props("flat dense no-caps color=cyan-4")

                    model_rows = [
                        {
                            "model": eval_data["models"][key].get("display_name", key),
                            "accuracy": f"{float(eval_data['models'][key]['eval_accuracy']):.2%}",
                            "macro_f1": f"{float(eval_data['models'][key]['macro_f1']):.4f}",
                            "weighted_f1": f"{float(eval_data['models'][key]['weighted_f1']):.4f}",
                        }
                        for key in eval_data.get("ranking", [])
                        if key in eval_data.get("models", {})
                    ]

                    ui.table(
                        columns=[
                            {"name": "model", "label": "Classifier", "field": "model", "align": "left"},
                            {"name": "accuracy", "label": "Accuracy", "field": "accuracy", "align": "center"},
                            {"name": "macro_f1", "label": "Macro F1", "field": "macro_f1", "align": "center"},
                            {"name": "weighted_f1", "label": "Weighted F1", "field": "weighted_f1", "align": "right"},
                        ],
                        rows=model_rows,
                        row_key="model",
                    ).classes("bv-table w-full").props("flat dense")

                    if model_data is None:
                        ui.label(eval_data["dataset_info"]).classes("text-xs text-rose-300 mt-3")

            if model_data and eval_data["feature_importances"]:
                with ui.card().classes("bv-card p-5 w-full"):
                    ui.plotly(
                        build_feature_importance_chart(
                            eval_data["feature_importances"],
                            limit=10,
                        )
                    ).classes("w-full")

            # Recent Analysis History Table
            with ui.card().classes("bv-card p-5 w-full"):
                with ui.row().classes("items-center justify-between w-full mb-3 flex-wrap gap-2"):
                    with ui.column().classes("gap-0.5"):
                        ui.label("Recent Analysis History").classes("text-base font-semibold text-slate-100")
                        ui.label(
                            "Live model predictions recorded in this browser session"
                        ).classes("text-xs text-slate-400")
                    ui.button(
                        "Classify Another Image",
                        icon="upload_file",
                        on_click=lambda: ui.navigate.to("/classification"),
                    ).props("outline dense no-caps color=sky-4").style("border-radius: 8px;")

                ui.table(
                    columns=[
                        {"name": "id", "label": "Case ID", "field": "id", "align": "left"},
                        {"name": "filename", "label": "Image File", "field": "filename", "align": "left"},
                        {"name": "model", "label": "Classifier", "field": "model", "align": "left"},
                        {"name": "prediction", "label": "Severity Category", "field": "prediction", "align": "left"},
                        {"name": "status", "label": "Mode", "field": "status", "align": "center"},
                        {"name": "timestamp", "label": "Timestamp", "field": "timestamp", "align": "right"},
                    ],
                    rows=session.history,
                    row_key="id",
                ).classes("bv-table w-full").props("flat")

