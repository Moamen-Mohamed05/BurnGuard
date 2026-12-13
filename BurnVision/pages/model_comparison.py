"""Model Comparison & Evaluation Dashboard page."""

from __future__ import annotations

from nicegui import ui

from components.charts import (
    build_confusion_matrix_heatmap,
    build_model_comparison_bar_chart,
)
from components.layout import page_layout
from components.metric_cards import render_page_header
from services.sample_data import get_model_evaluation_data
from state import model_loader


def register() -> None:
    """Register the Model Comparison route at `/models`."""

    @ui.page("/models")
    def model_comparison_page() -> None:
        eval_data = get_model_evaluation_data()
        is_demo = bool(eval_data.get("is_demo", True))
        classes = eval_data["classes"]
        models = eval_data["models"]
        has_real_model = model_loader.has_any_real_model()

        with page_layout(page_title="Model Comparison", current_path="/models"):
            render_page_header(
                title="Classifier Evaluation & Comparison",
                subtitle="Benchmarking XGBoost, LightGBM, Decision Tree, and Logistic Regression on 46 CV features",
                icon="leaderboard",
                is_demo=is_demo or (not has_real_model),
                badge_text="DEMO DATA" if is_demo else "EVALUATED METRICS",
            )

            # Clear DEMO DATA disclaimer
            if is_demo:
                with ui.element("div").classes("bv-disclaimer w-full p-4"):
                    with ui.row().classes("items-start gap-3 no-wrap"):
                        ui.icon("science").classes("text-amber-400 text-xl mt-0.5 shrink-0")
                        with ui.column().classes("gap-0.5"):
                            ui.label("DEMO DATA — Awaiting Actual Test Evaluation").classes(
                                "text-xs font-bold uppercase tracking-wider text-amber-300"
                            )
                            ui.label(
                                "All metrics and confusion matrices below are illustrative DEMO DATA placeholders. "
                                "No classifier is declared best-performing. Export real test scores to "
                                "`data/model_evaluation.json` to populate live benchmarks."
                            ).classes("text-xs text-slate-300 leading-relaxed")

            # Metrics Comparison Table
            table_rows = []
            for key, m in models.items():
                acc = m["demo_accuracy"] if is_demo else m["accuracy"]
                prec = m["demo_precision"] if is_demo else m["precision"]
                rec = m["demo_recall"] if is_demo else m["recall"]
                f1 = m["demo_f1"] if is_demo else m["f1_score"]
                artifact = model_loader.load_model(key)
                table_rows.append(
                    {
                        "model": m["display_name"],
                        "accuracy": f"{acc:.2f}%",
                        "precision": f"{prec:.2f}%",
                        "recall": f"{rec:.2f}%",
                        "f1_score": f"{f1:.2f}%",
                        "artifact_status": "Loaded (.joblib)" if artifact.is_available else "Not Connected",
                        "data_tag": "DEMO DATA" if is_demo else "LIVE EVAL",
                    }
                )

            with ui.card().classes("bv-card p-5 w-full"):
                with ui.row().classes("items-center justify-between w-full mb-3 flex-wrap gap-2"):
                    ui.label("Evaluation Metrics Summary").classes("text-base font-semibold text-slate-100")
                    ui.label(eval_data.get("dataset_info", "")).classes("text-xs text-slate-400")

                ui.table(
                    columns=[
                        {"name": "model", "label": "Classifier", "field": "model", "align": "left"},
                        {"name": "accuracy", "label": "Accuracy", "field": "accuracy", "align": "center"},
                        {"name": "precision", "label": "Precision", "field": "precision", "align": "center"},
                        {"name": "recall", "label": "Recall", "field": "recall", "align": "center"},
                        {"name": "f1_score", "label": "F1-Score", "field": "f1_score", "align": "center"},
                        {"name": "artifact_status", "label": "Model File", "field": "artifact_status", "align": "center"},
                        {"name": "data_tag", "label": "Metric Status", "field": "data_tag", "align": "right"},
                    ],
                    rows=table_rows,
                    row_key="model",
                ).classes("bv-table w-full").props("flat")

            # Plotly Bar Chart & Interactive Confusion Matrix Heatmap
            with ui.grid(columns=12).classes("w-full gap-5 grid-cols-1 lg:grid-cols-12"):
                with ui.card().classes("bv-card p-5 lg:col-span-7 w-full"):
                    ui.plotly(build_model_comparison_bar_chart(eval_data)).classes("w-full")

                with ui.card().classes("bv-card p-5 lg:col-span-5 w-full"):
                    model_options = {k: m["display_name"] for k, m in models.items()}
                    selected_key = {"val": "xgboost"}

                    with ui.row().classes("items-center justify-between w-full mb-2 flex-wrap gap-2"):
                        ui.label("Confusion Matrix").classes("text-base font-semibold text-slate-100")
                        selector = ui.select(
                            options=model_options,
                            value="xgboost",
                            label="Classifier",
                        ).props("dense outlined dark").classes("w-44")

                    cm_container = ui.column().classes("w-full")

                    def render_cm() -> None:
                        cm_container.clear()
                        m = models[selected_key["val"]]
                        with cm_container:
                            fig = build_confusion_matrix_heatmap(
                                matrix=m["confusion_matrix"],
                                classes=classes,
                                model_name=m["display_name"],
                                is_demo=is_demo,
                            )
                            ui.plotly(fig).classes("w-full")

                    def on_model_change(val: str) -> None:
                        selected_key["val"] = val
                        render_cm()

                    selector.on_value_change(lambda e: on_model_change(e.value))
                    render_cm()
