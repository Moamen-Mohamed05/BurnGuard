"""Multi-model benchmark evaluation and selected-model diagnostics."""

from __future__ import annotations

from nicegui import ui

from components.charts import (
    build_confusion_matrix_heatmap,
    build_feature_importance_chart,
    build_model_comparison_bar_chart,
    build_per_class_f1_comparison_chart,
)
from components.layout import page_layout
from components.metric_cards import render_kpi_card, render_page_header
from config import BURN_CLASSES
from services.sample_data import get_model_evaluation_data
from state import SessionWorkspace, get_session, model_loader


def register() -> None:
    """Register the multi-model evaluation route at `/models`."""

    @ui.page("/models")
    def model_comparison_page() -> None:
        report = get_model_evaluation_data(model_loader)
        models = report.get("models", {})
        ranking = [
            key for key in report.get("ranking", list(models)) if key in models
        ]
        has_real_model = bool(report.get("model_available"))
        session = get_session()

        with page_layout(page_title="Model Evaluation", current_path="/models"):
            render_page_header(
                title="Model Comparison & Evaluation",
                subtitle="Six-model benchmark ranking and model-specific evaluation diagnostics",
                icon="leaderboard",
                is_live=has_real_model,
                badge_text=(
                    model_loader.get_active_model_summary()
                    if has_real_model
                    else "BENCHMARK REPORT"
                ),
            )

            if not models:
                ui.label(report.get("dataset_info", "Evaluation report unavailable.")).classes(
                    "text-sm text-rose-300"
                )
                return

            best_key = str(report.get("best_model_key", ranking[0]))
            best_model = models.get(best_key, models[ranking[0]])
            with ui.grid(columns=4).classes(
                "w-full gap-4 grid-cols-1 sm:grid-cols-2 lg:grid-cols-4"
            ):
                render_kpi_card(
                    title="Evaluation Winner",
                    value=best_model.get("display_name", best_key),
                    subtitle="Automatically ranked benchmark winner",
                    icon="emoji_events",
                    accent_color="#f59e0b",
                )
                render_kpi_card(
                    title="Eval Accuracy",
                    value=f"{float(best_model['eval_accuracy']):.2%}",
                    subtitle=report.get("dataset_info", ""),
                    icon="verified",
                    accent_color="#38bdf8",
                )
                render_kpi_card(
                    title="Macro F1",
                    value=f"{float(best_model['macro_f1']):.4f}",
                    subtitle="Winner's unweighted class average",
                    icon="analytics",
                    accent_color="#10b981",
                )
                render_kpi_card(
                    title="Weighted F1",
                    value=f"{float(best_model['weighted_f1']):.2%}",
                    subtitle="Winner's support-weighted score",
                    icon="insights",
                    accent_color="#06b6d4",
                )

            with ui.card().classes("bv-card p-5 w-full"):
                ui.label("Full Model Comparison").classes(
                    "text-base font-semibold text-slate-100 mb-3"
                )
                sorted_keys = sorted(
                    ranking,
                    key=lambda key: (
                        -float(models[key].get("weighted_f1", 0.0)),
                        -float(models[key].get("eval_accuracy", 0.0)),
                    ),
                )
                rows = []
                for rank, key in enumerate(sorted_keys, start=1):
                    model = models[key]
                    rows.append(
                        {
                            "rank": rank,
                            "model": model.get("display_name", key),
                            "train_acc": f"{float(model['train_accuracy']):.2%}",
                            "eval_acc": f"{float(model['eval_accuracy']):.2%}",
                            "gap": f"{float(model['overfitting_gap']):.2%}",
                            "precision": f"{float(model['macro_precision']):.4f}",
                            "recall": f"{float(model['macro_recall']):.4f}",
                            "macro_f1": f"{float(model['macro_f1']):.4f}",
                            "weighted_f1": f"{float(model['weighted_f1']):.4f}",
                            "features": (
                                f"{int(model['selected_features_count'])}/"
                                f"{int(model['total_features_count'])}"
                            ),
                            "inference_ms": f"{float(model['avg_inference_ms']):.3f}",
                        }
                    )

                ui.table(
                    columns=[
                        {"name": "rank", "label": "#", "field": "rank", "align": "center"},
                        {"name": "model", "label": "Model", "field": "model", "align": "left"},
                        {"name": "train_acc", "label": "Train Acc", "field": "train_acc", "align": "center"},
                        {"name": "eval_acc", "label": "Eval Acc", "field": "eval_acc", "align": "center"},
                        {"name": "gap", "label": "Overfitting Gap", "field": "gap", "align": "center"},
                        {"name": "precision", "label": "Macro Precision", "field": "precision", "align": "center"},
                        {"name": "recall", "label": "Macro Recall", "field": "recall", "align": "center"},
                        {"name": "macro_f1", "label": "Macro F1", "field": "macro_f1", "align": "center"},
                        {"name": "weighted_f1", "label": "Weighted F1", "field": "weighted_f1", "align": "center"},
                        {"name": "features", "label": "Selected Features", "field": "features", "align": "center"},
                        {"name": "inference_ms", "label": "Inference (ms)", "field": "inference_ms", "align": "right"},
                    ],
                    rows=rows,
                    row_key="model",
                ).classes("bv-table w-full").props("flat dense")

            with ui.grid(columns=12).classes(
                "w-full gap-5 grid-cols-1 lg:grid-cols-12"
            ):
                with ui.card().classes("bv-card p-5 lg:col-span-6 w-full"):
                    ui.plotly(build_model_comparison_bar_chart(report)).classes("w-full")
                with ui.card().classes("bv-card p-5 lg:col-span-6 w-full"):
                    ui.plotly(build_per_class_f1_comparison_chart(report)).classes("w-full")

            with ui.card().classes("bv-card p-5 w-full"):
                with ui.row().classes("items-end justify-between w-full flex-wrap gap-3"):
                    model_select = ui.select(
                        options={
                            key: models[key].get("display_name", key)
                            for key in ranking
                        },
                        value=best_key,
                        label="Inspect Model Evaluation",
                    ).props("outlined dark").classes("w-full max-w-md")
                    ui.button(
                        f"Use Winner for Classification ({best_model.get('display_name', best_key)})",
                        icon="emoji_events",
                        on_click=lambda: _select_winner(session, best_key),
                    ).props("unelevated no-caps color=amber-7")

                selected_container = ui.column().classes("w-full mt-4")

                def render_selected_model(model_key: str) -> None:
                    model_data = models[model_key]
                    selected_name = model_data.get("display_name", model_key)
                    selected_classes = list(report.get("classes", BURN_CLASSES))
                    matrix = model_data["confusion_matrix"]
                    per_class = model_data["per_class"]
                    report_class_names = report.get("class_names", list(per_class))
                    importances = [
                        {"feature": name, "importance": float(value)}
                        for name, value in model_data.get("top_features", {}).items()
                    ]

                    selected_container.clear()
                    with selected_container:
                        ui.label(f"{selected_name} — Evaluation Details").classes(
                            "text-base font-semibold text-slate-100 mb-3"
                        )
                        with ui.grid(columns=12).classes(
                            "w-full gap-5 grid-cols-1 lg:grid-cols-12"
                        ):
                            with ui.card().classes("bv-card p-4 lg:col-span-5 w-full"):
                                ui.plotly(
                                    build_confusion_matrix_heatmap(
                                        matrix=matrix,
                                        classes=selected_classes,
                                        model_name=selected_name,
                                    )
                                ).classes("w-full")
                                ui.table(
                                    columns=[
                                        {"name": "actual", "label": "Actual / Predicted", "field": "actual", "align": "left"},
                                        *[
                                            {
                                                "name": f"class_{index}",
                                                "label": selected_classes[index],
                                                "field": f"class_{index}",
                                                "align": "center",
                                            }
                                            for index in range(len(selected_classes))
                                        ],
                                    ],
                                    rows=[
                                        {
                                            "actual": class_name,
                                            **{
                                                f"class_{index}": count
                                                for index, count in enumerate(matrix[row_index])
                                            },
                                        }
                                        for row_index, class_name in enumerate(selected_classes)
                                    ],
                                    row_key="actual",
                                ).classes("bv-table w-full").props("flat dense")

                            with ui.card().classes("bv-card p-4 lg:col-span-7 w-full"):
                                ui.label("Per-Class Precision / Recall / F1 / Support").classes(
                                    "text-sm font-semibold text-slate-200 mb-2"
                                )
                                class_rows = []
                                for index, class_key in enumerate(report_class_names):
                                    values = per_class.get(class_key)
                                    if values is None:
                                        continue
                                    class_rows.append(
                                        {
                                            "class": selected_classes[index],
                                            "precision": f"{float(values['precision']):.4f}",
                                            "recall": f"{float(values['recall']):.4f}",
                                            "f1": f"{float(values['f1_score']):.4f}",
                                            "support": f"{int(values['support']):,}",
                                        }
                                    )
                                ui.table(
                                    columns=[
                                        {"name": "class", "label": "Class", "field": "class", "align": "left"},
                                        {"name": "precision", "label": "Precision", "field": "precision", "align": "center"},
                                        {"name": "recall", "label": "Recall", "field": "recall", "align": "center"},
                                        {"name": "f1", "label": "F1", "field": "f1", "align": "center"},
                                        {"name": "support", "label": "Support", "field": "support", "align": "right"},
                                    ],
                                    rows=class_rows,
                                    row_key="class",
                                ).classes("bv-table w-full").props("flat")
                                ui.plotly(
                                    build_feature_importance_chart(importances, limit=15)
                                ).classes("w-full mt-4")

                model_select.on_value_change(
                    lambda event: render_selected_model(event.value)
                )
                render_selected_model(best_key)


def _select_winner(session: SessionWorkspace, model_key: str) -> None:
    """Set the current browser session's classifier to the benchmark winner."""
    session.selected_model_key = model_key
    ui.notify("Evaluation winner selected for Burn Classification.", type="positive")
