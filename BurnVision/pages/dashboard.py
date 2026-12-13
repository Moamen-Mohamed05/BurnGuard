"""Overview Dashboard page for BurnVision."""

from __future__ import annotations

from pathlib import Path

from nicegui import ui

from components.charts import build_burn_distribution_chart
from components.layout import page_layout
from components.metric_cards import (
    render_kpi_card,
    render_medical_disclaimer,
    render_page_header,
)
from config import APP_NAME, ASSETS_DIR, BURN_CLASSES, CLASS_METADATA
from services.sample_data import get_model_evaluation_data
from state import get_session, model_loader


def register() -> None:
    """Register the Overview Dashboard route at `/`."""

    @ui.page("/")
    def dashboard_page() -> None:
        session = get_session()
        has_real_model = model_loader.has_any_real_model()
        eval_data = get_model_evaluation_data()
        eval_is_demo = bool(eval_data.get("is_demo", True))

        # Compute live class distribution from session history (sample + user analyses)
        counts: dict[str, int] = {cls_name: 0 for cls_name in BURN_CLASSES}
        for row in session.history:
            pred = row.get("prediction", "")
            if pred in counts:
                counts[pred] += 1

        total_analyzed = len(session.history)

        with page_layout(page_title="Overview Dashboard", current_path="/"):
            render_page_header(
                title="Clinical Burn Assessment Overview",
                subtitle="Interpretable Digital Image Processing & Classical Machine Learning Workspace",
                icon="dashboard",
                is_demo=not has_real_model,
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
                                "processing pipeline and 46 handcrafted features."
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
                    title="Total Analyzed Images",
                    value=str(total_analyzed),
                    subtitle=f"{session.user_analyses_count} session + {total_analyzed - session.user_analyses_count} sample",
                    icon="collections",
                    accent_color="#38bdf8",
                    badge_text="SAMPLE + SESSION" if not has_real_model else None,
                )
                render_kpi_card(
                    title="First-Degree Burns",
                    value=str(counts[BURN_CLASSES[0]]),
                    subtitle=CLASS_METADATA[BURN_CLASSES[0]]["clinical_layer"],
                    icon="looks_one",
                    accent_color=CLASS_METADATA[BURN_CLASSES[0]]["color"],
                )
                render_kpi_card(
                    title="Second-Degree Burns",
                    value=str(counts[BURN_CLASSES[1]]),
                    subtitle=CLASS_METADATA[BURN_CLASSES[1]]["clinical_layer"],
                    icon="looks_two",
                    accent_color=CLASS_METADATA[BURN_CLASSES[1]]["color"],
                )
                render_kpi_card(
                    title="Third-Degree Burns",
                    value=str(counts[BURN_CLASSES[2]]),
                    subtitle=CLASS_METADATA[BURN_CLASSES[2]]["clinical_layer"],
                    icon="looks_3",
                    accent_color=CLASS_METADATA[BURN_CLASSES[2]]["color"],
                )

            # Main Two-Column Row: Distribution Chart + Model Performance Summary
            with ui.grid(columns=12).classes("w-full gap-5 grid-cols-1 lg:grid-cols-12"):
                with ui.card().classes("bv-card p-5 lg:col-span-5 w-full"):
                    with ui.row().classes("items-center justify-between w-full mb-2"):
                        ui.label("Classification Breakdown").classes("text-base font-semibold text-slate-100")
                        ui.label("SAMPLE DATA" if session.user_analyses_count == 0 else "MIXED SAMPLE/DEMO").classes(
                            "bv-badge-demo"
                        )
                    fig = build_burn_distribution_chart(counts=counts, is_demo=not has_real_model)
                    ui.plotly(fig).classes("w-full")

                with ui.card().classes("bv-card p-5 lg:col-span-7 w-full"):
                    with ui.row().classes("items-center justify-between w-full mb-3"):
                        with ui.column().classes("gap-0.5"):
                            ui.label("Model Performance Summary").classes("text-base font-semibold text-slate-100")
                            ui.label(
                                "Four classical ML classifiers trained on 46 handcrafted CV features"
                            ).classes("text-xs text-slate-400")
                        with ui.row().classes("items-center gap-2"):
                            if eval_is_demo:
                                ui.label("DEMO DATA").classes("bv-badge-demo")
                            ui.button(
                                "Full Comparison",
                                icon="arrow_forward",
                                on_click=lambda: ui.navigate.to("/models"),
                            ).props("flat dense no-caps color=cyan-4")

                    model_rows = []
                    for m in eval_data["models"].values():
                        acc = m["demo_accuracy"] if eval_is_demo else m["accuracy"]
                        f1 = m["demo_f1"] if eval_is_demo else m["f1_score"]
                        model_rows.append(
                            {
                                "model": m["display_name"],
                                "accuracy": f"{acc:.1f}%",
                                "f1": f"{f1:.1f}%",
                                "source": "DEMO DATA" if eval_is_demo else "EVALUATED",
                            }
                        )

                    ui.table(
                        columns=[
                            {"name": "model", "label": "Classifier", "field": "model", "align": "left"},
                            {"name": "accuracy", "label": "Accuracy", "field": "accuracy", "align": "center"},
                            {"name": "f1", "label": "F1-Score", "field": "f1", "align": "center"},
                            {"name": "source", "label": "Data Source", "field": "source", "align": "right"},
                        ],
                        rows=model_rows,
                        row_key="model",
                    ).classes("bv-table w-full").props("flat dense")

                    ui.label(
                        "Note: Placeholder evaluation metrics are shown strictly for layout verification. "
                        "No classifier is assumed to be best-performing until real test results are loaded."
                    ).classes("text-xs text-slate-400 mt-3")

            # Recent Analysis History Table
            with ui.card().classes("bv-card p-5 w-full"):
                with ui.row().classes("items-center justify-between w-full mb-3 flex-wrap gap-2"):
                    with ui.column().classes("gap-0.5"):
                        ui.label("Recent Analysis History").classes("text-base font-semibold text-slate-100")
                        ui.label(
                            "Includes clearly labeled sample records plus any analyses performed in this session"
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

            render_medical_disclaimer(compact=True)
