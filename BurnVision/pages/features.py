"""Feature Extraction Visualization page for the 46 handcrafted CV features."""

from __future__ import annotations

from nicegui import ui

from components.charts import (
    build_feature_category_chart,
    build_feature_preview_bar_chart,
)
from components.layout import page_layout
from components.metric_cards import render_kpi_card, render_page_header
from config import EXPECTED_FEATURE_COUNT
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
        if feature_result is None and session.uploaded_bytes is not None:
            if session.processed_bundle is None:
                session.processed_bundle = image_processor.run_pipeline(
                    session.uploaded_bytes, session.uploaded_filename
                )
            feature_result = feature_extractor.extract(session.processed_bundle)
            session.feature_result = feature_result

        is_demo_features = True if feature_result is None else feature_result.is_demo

        with page_layout(page_title="Feature Extraction (46 Features)", current_path="/features"):
            render_page_header(
                title="Handcrafted Feature Extraction",
                subtitle="46 Color, Shape, and Texture descriptors extracted from the segmented burn lesion",
                icon="analytics",
                is_demo=is_demo_features or (not has_real_model),
                badge_text="DEMO PLACEHOLDER VECTOR" if is_demo_features else "LIVE 46 FEATURES",
            )

            # Explicit transparency banner
            with ui.element("div").classes("bv-disclaimer w-full p-4"):
                with ui.row().classes("items-start gap-3 no-wrap"):
                    ui.icon("info").classes("text-amber-400 text-xl mt-0.5 shrink-0")
                    with ui.column().classes("gap-0.5"):
                        ui.label("Feature Schema & Demo Values Notice").classes(
                            "text-xs font-bold uppercase tracking-wider text-amber-300"
                        )
                        ui.label(
                            "Until your team supplies `models/feature_schema.json` and connects the exact "
                            "46-feature extraction logic in `services/feature_extractor.py`, BurnVision displays "
                            "clearly labeled placeholder slots and simulated DEMO values—never fabricated clinical claims."
                        ).classes("text-xs text-slate-300 leading-relaxed")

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
                        "mode": "DEMO PLACEHOLDER" if r.is_demo else "LIVE",
                    }
                    for r in feature_result.records
                ]
            else:
                schema_preview = feature_extractor.get_schema_preview()
                counts = {"Color": 0, "Shape": 0, "Texture": 0}
                for item in schema_preview:
                    counts[item["category"]] = counts.get(item["category"], 0) + 1
                records = [
                    {
                        "index": item["index"],
                        "name": item["name"],
                        "category": item["category"],
                        "value": "No image analyzed yet",
                        "raw_value": 0.0,
                        "description": item["description"],
                        "mode": "SCHEMA SLOT",
                    }
                    for item in schema_preview
                ]

            # KPI Summary Cards
            with ui.grid(columns=4).classes("w-full gap-4 grid-cols-1 sm:grid-cols-2 lg:grid-cols-4"):
                render_kpi_card(
                    title="Total Feature Vector",
                    value=str(EXPECTED_FEATURE_COUNT),
                    subtitle="Fixed length expected by ML classifiers",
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
                        build_feature_category_chart(counts, is_demo=is_demo_features)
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
                                is_demo=is_demo_features,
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

            # Complete Filterable 46-Feature Table
            with ui.card().classes("bv-card p-5 w-full"):
                with ui.row().classes("items-center justify-between w-full mb-3 flex-wrap gap-3"):
                    with ui.column().classes("gap-0.5"):
                        ui.label("46-Feature Vector Specification & Values").classes(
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
