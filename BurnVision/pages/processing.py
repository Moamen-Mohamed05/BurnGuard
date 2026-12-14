"""Interactive 12-stage Image Processing Visualization page."""

from __future__ import annotations

from nicegui import ui

from components.layout import page_layout
from components.metric_cards import render_page_header
from services.image_processor import ProcessedImageBundle
from services.sample_data import generate_synthetic_test_image
from state import get_session, image_processor, model_loader


def register() -> None:
    """Register the Image Processing Visualization route at `/processing`."""

    @ui.page("/processing")
    def processing_page() -> None:
        session = get_session()
        has_real_model = model_loader.has_any_real_model()

        with page_layout(page_title="Image Processing Pipeline", current_path="/processing"):
            render_page_header(
                title="12-Stage DIP Pipeline Visualization",
                subtitle="Step-by-step OpenCV noise reduction, color space mapping, contrast enhancement, morphology & edge detection",
                icon="tune",
                is_live=has_real_model,
                badge_text=(
                    model_loader.get_active_model_summary()
                    if has_real_model
                    else "MODEL UNAVAILABLE"
                ),
            )

            content_container = ui.column().classes("w-full gap-5")

            def load_synthetic_sample(variant: str) -> None:
                raw_bytes, filename = generate_synthetic_test_image(variant=variant)
                session.uploaded_bytes = raw_bytes
                session.uploaded_filename = filename
                session.validation = image_processor.validate_image_bytes(raw_bytes, filename)
                session.processed_bundle = image_processor.run_pipeline(raw_bytes, filename)
                session.selected_stage_index = 0
                ui.notify(f"Loaded synthetic phantom '{filename}' through OpenCV pipeline.", type="info")
                render_content()

            def render_content() -> None:
                content_container.clear()
                bundle: ProcessedImageBundle | None = session.processed_bundle

                # Auto-process uploaded bytes if user navigated here right after uploading
                if bundle is None and session.uploaded_bytes is not None:
                    bundle = image_processor.run_pipeline(
                        session.uploaded_bytes, session.uploaded_filename
                    )
                    session.processed_bundle = bundle

                with content_container:
                    if bundle is None:
                        _render_empty_state(load_synthetic_sample)
                        return

                    stages = bundle.stages
                    total = len(stages)
                    idx = max(0, min(session.selected_stage_index, total - 1))
                    active_stage = stages[idx]
                    original_stage = stages[0]

                    # Top Control & Metadata Bar
                    with ui.card().classes("bv-card p-4 w-full"):
                        with ui.row().classes("items-center justify-between w-full flex-wrap gap-3"):
                            with ui.row().classes("items-center gap-3 flex-wrap"):
                                ui.icon("image").classes("text-cyan-400 text-xl")
                                with ui.column().classes("gap-0"):
                                    ui.label(f"Active Image: {bundle.filename}").classes(
                                        "text-sm font-semibold text-slate-100"
                                    )
                                    stats = bundle.image_stats
                                    ui.label(
                                        f"Original: {stats['original_resolution']} • "
                                        f"Pipeline: {stats['processed_resolution']} • "
                                        f"ROI Coverage: {stats['roi_area_percent']}% • "
                                        f"Otsu T={stats['otsu_threshold']}"
                                    ).classes("text-xs text-slate-400")

                            with ui.row().classes("items-center gap-2"):
                                ui.button(
                                    "Previous",
                                    icon="chevron_left",
                                    on_click=lambda: _step_stage(-1, total),
                                ).props("outline dense no-caps color=sky-4").set_enabled(idx > 0)
                                ui.label(f"Stage {idx + 1} / {total}").classes(
                                    "text-xs font-semibold text-slate-200 px-2"
                                )
                                ui.button(
                                    "Next",
                                    icon="chevron_right",
                                    on_click=lambda: _step_stage(1, total),
                                ).props("outline dense no-caps color=sky-4").set_enabled(idx < total - 1)
                                ui.button(
                                    "Upload New",
                                    icon="upload_file",
                                    on_click=lambda: ui.navigate.to("/classification"),
                                ).props("unelevated dense no-caps").style(
                                    "background: #2563eb; color: white; border-radius: 8px; padding: 4px 12px;"
                                )

                    # Stage Selector Pills (all 12 stages)
                    with ui.card().classes("bv-card p-4 w-full"):
                        ui.label("Pipeline Stages (Click to Inspect)").classes(
                            "text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3"
                        )
                        with ui.grid(columns=6).classes(
                            "w-full gap-2 grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6"
                        ):
                            for s_idx, stage in enumerate(stages):
                                pill_cls = (
                                    "bv-stage-pill bv-stage-pill-active"
                                    if s_idx == idx
                                    else "bv-stage-pill"
                                )
                                with ui.element("div").classes(pill_cls).on(
                                    "click", lambda _, target=s_idx: _select_stage(target)
                                ):
                                    ui.label(f"{stage.index:02d}. {stage.category}").classes(
                                        "text-[10px] uppercase tracking-wider text-cyan-300"
                                    )
                                    ui.label(stage.title).classes("text-xs truncate mt-0.5")

                    # Side-by-Side Comparison View (Original vs Selected Stage)
                    with ui.grid(columns=12).classes("w-full gap-5 grid-cols-1 lg:grid-cols-12"):
                        with ui.card().classes("bv-card p-5 lg:col-span-6 w-full"):
                            with ui.row().classes("items-center justify-between w-full mb-3"):
                                ui.label("Stage 01 • Original Reference").classes(
                                    "text-sm font-semibold text-slate-200"
                                )
                                ui.label("Input RGB").classes("bv-badge-info")
                            with ui.element("div").classes("bv-image-frame w-full flex justify-center p-2"):
                                ui.image(original_stage.image_data_url).classes(
                                    "w-full max-h-80 object-contain rounded-lg"
                                )
                            ui.label(original_stage.explanation).classes(
                                "text-xs text-slate-400 mt-3 leading-relaxed"
                            )

                        with ui.card().classes("bv-card-accent p-5 lg:col-span-6 w-full"):
                            with ui.row().classes("items-center justify-between w-full mb-3"):
                                ui.label(f"Stage {active_stage.index:02d} • {active_stage.title}").classes(
                                    "text-sm font-semibold text-slate-100"
                                )
                                ui.label(active_stage.category).classes("bv-badge-info")
                            with ui.element("div").classes("bv-image-frame w-full flex justify-center p-2"):
                                ui.image(active_stage.image_data_url).classes(
                                    "w-full max-h-80 object-contain rounded-lg"
                                )
                            ui.label(active_stage.explanation).classes(
                                "text-xs text-slate-300 mt-3 leading-relaxed"
                            )
                            ui.label(f"Parameters: {active_stage.parameters}").classes(
                                "text-xs text-cyan-300 font-mono mt-2"
                            )

                    # Complete 12-Stage Gallery Overview
                    with ui.card().classes("bv-card p-5 w-full"):
                        with ui.row().classes("items-center justify-between w-full mb-4"):
                            with ui.column().classes("gap-0.5"):
                                ui.label("Complete 12-Stage Pipeline Gallery").classes(
                                    "text-base font-semibold text-slate-100"
                                )
                                ui.label("Click any stage card to load it into the comparison viewer above").classes(
                                    "text-xs text-slate-400"
                                )

                        with ui.grid(columns=4).classes(
                            "w-full gap-4 grid-cols-1 sm:grid-cols-2 lg:grid-cols-4"
                        ):
                            for s_idx, stage in enumerate(stages):
                                border_cls = (
                                    "bv-card-accent" if s_idx == idx else "bv-card bv-card-interactive"
                                )
                                with ui.card().classes(f"{border_cls} p-3 cursor-pointer").on(
                                    "click", lambda _, target=s_idx: _select_stage(target)
                                ):
                                    with ui.row().classes("items-center justify-between w-full mb-2"):
                                        ui.label(f"{stage.index:02d}. {stage.title}").classes(
                                            "text-xs font-semibold text-slate-100 truncate"
                                        )
                                    with ui.element("div").classes("bv-image-frame w-full mb-2"):
                                        ui.image(stage.image_data_url).classes("w-full h-36 object-contain")
                                    ui.label(stage.parameters).classes(
                                        "text-[11px] text-cyan-400 font-mono truncate"
                                    )

            def _select_stage(target_idx: int) -> None:
                session.selected_stage_index = target_idx
                render_content()

            def _step_stage(delta: int, total: int) -> None:
                session.selected_stage_index = max(0, min(total - 1, session.selected_stage_index + delta))
                render_content()

            render_content()


def _render_empty_state(on_load_sample: object) -> None:
    """Render an informative empty state with option to upload or test with a synthetic phantom."""
    with ui.card().classes("bv-card p-8 w-full items-center text-center"):
        ui.icon("photo_library").classes("text-5xl text-cyan-400 mb-3")
        ui.label("No Image Loaded in Pipeline").classes("text-xl font-semibold text-slate-100")
        ui.label(
            "Upload a skin burn image on the Burn Classification page, or load a non-clinical "
            "synthetic phantom image below to inspect all 12 OpenCV processing stages."
        ).classes("text-sm text-slate-400 max-w-xl mt-1 mb-5")

        with ui.row().classes("gap-3 flex-wrap justify-center"):
            ui.button(
                "Go to Burn Classification",
                icon="biotech",
                on_click=lambda: ui.navigate.to("/classification"),
            ).props("unelevated no-caps").style(
                "background: linear-gradient(135deg, #2563eb, #06b6d4); color: white; border-radius: 10px;"
            )
            ui.button(
                "Load Synthetic Phantom (Test DIP)",
                icon="science",
                on_click=lambda: on_load_sample("blister"),  # type: ignore[operator]
            ).props("outline no-caps color=cyan-4").style("border-radius: 10px;")
