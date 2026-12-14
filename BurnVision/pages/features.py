"""Feature Analysis page for the trained model's 107 real input features."""

from __future__ import annotations

from nicegui import ui

from components.charts import (
    build_feature_category_chart,
    build_feature_preview_bar_chart,
)
from components.layout import page_layout
from components.metric_cards import render_kpi_card, render_page_header
from config import (
    EXPECTED_ENGINEERED_FEATURE_COUNT,
    EXPECTED_FEATURE_COUNT,
)
from services.feature_extractor import FeatureExtractionResult
from state import feature_extractor, get_session, image_processor, model_loader


def register() -> None:
    """Register the Feature Extraction page route at `/features`."""

    @ui.page("/features")
    def features_page() -> None:
        session = get_session()
        has_real_model = model_loader.has_any_real_model()

        # Ensure features are computed if an image is already loaded in session
        feature_result: FeatureExtractionResult | None = session.feature_result
        if (
            feature_result is None
            and session.uploaded_bytes is not None
            and has_real_model
        ):
            if session.processed_bundle is None:
                session.processed_bundle = image_processor.run_pipeline(
                    session.uploaded_bytes, session.uploaded_filename
                )
            feature_result = feature_extractor.extract(
                session.processed_bundle,
                raw_bytes=session.uploaded_bytes,
                model_key=session.selected_model_key,
            )
            session.feature_result = feature_result

        with page_layout(page_title="Feature Extraction", current_path="/features"):
            render_page_header(
                title="Model Feature Extraction",
                subtitle="46 base DIP descriptors expanded into the model's exact 107 engineered inputs",
                icon="analytics",
                is_live=has_real_model,
                badge_text=(
                    model_loader.get_active_model_summary()
                    if has_real_model
                    else "MODEL UNAVAILABLE"
                ),
            )

            if not has_real_model:
                ui.label("The trained model bundle is unavailable; real feature values cannot be loaded.").classes(
                    "text-sm text-rose-300"
                )

            # Determine category counts and rows
            if feature_result is not None:
                counts = feature_result.category_counts
                records = [
                    {
                        "index": r.index + 1,
                        "name": r.name,
                        "category": r.category,
                        "value": r.display_value,
                        "raw_value": r.value if r.value is not None else 0.0,
                        "description": r.description,
                        "mode": "LIVE MODEL INPUT",
                    }
                    for r in feature_result.records
                ]
            else:
                schema_preview = feature_extractor.get_schema_preview(
                    model_key=session.selected_model_key
                )
                counts = {"Color": 0, "Shape": 0, "Texture": 0}
                for item in schema_preview:
                    counts[item["category"]] = counts.get(item["category"], 0) + 1
                records = [
                    {
                        "index": item["index"],
                        "name": item["name"],
                        "category": item["category"],
                        "value": "Awaiting image",
                        "raw_value": 0.0,
                        "description": item["description"],
                        "mode": "MODEL INPUT",
                    }
                    for item in schema_preview
                ]

            # KPI Summary Cards
            with ui.grid(columns=4).classes("w-full gap-4 grid-cols-1 sm:grid-cols-2 lg:grid-cols-4"):
                render_kpi_card(
                    title="Engineered Model Inputs",
                    value=str(EXPECTED_ENGINEERED_FEATURE_COUNT),
                    subtitle=f"Generated from {EXPECTED_FEATURE_COUNT} base DIP features",
                    icon="dataset",
                    accent_color="#38bdf8",
                )
                render_kpi_card(
                    title="Color Features",
                    value=str(counts.get("Color", 0)),
                    subtitle="CIE Lab & HSV chromatic descriptors",
                    icon="palette",
                    accent_color="#06b6d4",
                )
                render_kpi_card(
                    title="Shape Features",
                    value=str(counts.get("Shape", 0)),
                    subtitle="Chain Code / Shape Number & geometry",
                    icon="pentagon",
                    accent_color="#3b82f6",
                )
                render_kpi_card(
                    title="Texture Features",
                    value=str(counts.get("Texture", 0)),
                    subtitle="GLCM spatial co-occurrence statistics",
                    icon="grid_on",
                    accent_color="#10b981",
                )

            # Charts Row
            with ui.grid(columns=12).classes("w-full gap-5 grid-cols-1 lg:grid-cols-12"):
                with ui.card().classes("bv-card p-5 lg:col-span-5 w-full"):
                    ui.plotly(
                        build_feature_category_chart(counts)
                    ).classes("w-full")

                with ui.card().classes("bv-card p-5 lg:col-span-7 w-full"):
                    chart_holder = ui.column().classes("w-full")
                    category_state = {"selected": "Color"}

                    def render_category_chart() -> None:
                        chart_holder.clear()
                        with chart_holder:
                            if feature_result is None:
                                ui.label(
                                    "Analyze or upload an image on the Burn Classification page to preview "
                                    "the extracted feature profile chart."
                                ).classes("text-sm text-slate-400 py-10 text-center w-full")
                                ui.button(
                                    "Go to Burn Classification",
                                    icon="biotech",
                                    on_click=lambda: ui.navigate.to("/classification"),
                                ).props("outline no-caps color=cyan-4").classes("mx-auto")
                                return

                            cat = category_state["selected"]
                            filtered = [r for r in records if r["category"] == cat]
                            fig = build_feature_preview_bar_chart(
                                names=[r["name"] for r in filtered],
                                values=[float(r["raw_value"]) for r in filtered],
                                category=cat,
                            )
                            ui.plotly(fig).classes("w-full")

                    with ui.row().classes("items-center justify-between w-full mb-2 flex-wrap gap-2"):
                        ui.label("Category Feature Profile").classes("text-base font-semibold text-slate-100")
                        ui.toggle(
                            ["Color", "Shape", "Texture"],
                            value="Color",
                            on_change=lambda e: _on_cat_change(e.value),
                        ).props("no-caps dense color=cyan-7 text-color=white")

                    def _on_cat_change(val: str) -> None:
                        category_state["selected"] = val
                        render_category_chart()

                    render_category_chart()

            # Complete Filterable 107-Feature Table
            with ui.card().classes("bv-card p-5 w-full"):
                with ui.row().classes("items-center justify-between w-full mb-3 flex-wrap gap-3"):
                    with ui.column().classes("gap-0.5"):
                        ui.label("107 Engineered Model Features & Values").classes(
                            "text-base font-semibold text-slate-100"
                        )
                        ui.label(
                            f"Active Image: {session.uploaded_filename or 'None (Showing Schema Slots)'}"
                        ).classes("text-xs text-slate-400")

                    filter_select = ui.select(
                        options=["All Categories", "Color", "Shape", "Texture"],
                        value="All Categories",
                        label="Filter Category",
                    ).props("dense outlined dark").classes("w-48")

                table_container = ui.column().classes("w-full")

                def render_table(category_filter: str) -> None:
                    table_container.clear()
                    filtered_rows = (
                        records
                        if category_filter == "All Categories"
                        else [r for r in records if r["category"] == category_filter]
                    )
                    with table_container:
                        ui.table(
                            columns=[
                                {"name": "index", "label": "#", "field": "index", "align": "center"},
                                {"name": "category", "label": "Category", "field": "category", "align": "left"},
                                {"name": "name", "label": "Feature Identifier", "field": "name", "align": "left"},
                                {"name": "value", "label": "Extracted Value", "field": "value", "align": "right"},
                                {"name": "mode", "label": "Status", "field": "mode", "align": "center"},
                                {"name": "description", "label": "Description", "field": "description", "align": "left"},
                            ],
                            rows=filtered_rows,
                            row_key="index",
                            pagination={"rowsPerPage": 15},
                        ).classes("bv-table w-full").props("flat dense")

                filter_select.on_value_change(lambda e: render_table(e.value))
                render_table("All Categories")
