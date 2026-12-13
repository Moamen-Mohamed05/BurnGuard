"""Burn Classification page with drag-and-drop upload, validation, and ML/DEMO inference."""

from __future__ import annotations

from nicegui import run, ui
from nicegui.events import UploadEventArguments

from components.layout import page_layout
from components.metric_cards import (
    render_medical_disclaimer,
    render_mode_badge,
    render_page_header,
)
from config import CLASS_METADATA, MAX_UPLOAD_SIZE_BYTES, MODEL_REGISTRY
from services.image_processor import encode_rgb_to_data_url
from services.prediction_service import PredictionResult
from services.sample_data import generate_synthetic_test_image
from state import (
    get_session,
    image_processor,
    model_loader,
    prediction_service,
)


def register() -> None:
    """Register the Burn Classification route at `/classification`."""

    @ui.page("/classification")
    def classification_page() -> None:
        session = get_session()
        has_real_model = model_loader.has_any_real_model()

        with page_layout(page_title="Burn Classification", current_path="/classification"):
            render_page_header(
                title="Skin Burn Severity Classification",
                subtitle="Upload a skin burn image to run the 12-stage DIP pipeline, 46-feature extractor, and ML classifier",
                icon="biotech",
                is_demo=not has_real_model,
            )

            if not has_real_model:
                with ui.element("div").classes("bv-disclaimer w-full p-4"):
                    with ui.row().classes("items-start gap-3 no-wrap"):
                        ui.icon("science").classes("text-amber-400 text-xl mt-0.5 shrink-0")
                        with ui.column().classes("gap-0.5"):
                            ui.label("DEMO MODE ACTIVE — No Trained ML Model Connected").classes(
                                "text-xs font-bold uppercase tracking-wider text-amber-300"
                            )
                            ui.label(
                                "Image validation and all 12 OpenCV DIP stages run live on your uploaded image. "
                                "Classification results are simulated DEMO outputs until trained .joblib models "
                                "and the 46-feature extractor are connected."
                            ).classes("text-xs text-slate-300 leading-relaxed")

            # Main 2-column workspace
            with ui.grid(columns=12).classes("w-full gap-5 grid-cols-1 lg:grid-cols-12"):
                # LEFT COLUMN: Upload, Validation, Model Selection, Actions
                with ui.column().classes("lg:col-span-5 w-full gap-5"):
                    with ui.card().classes("bv-card p-5 w-full"):
                        with ui.row().classes("items-center justify-between w-full mb-3"):
                            ui.label("1. Upload Burn Image").classes(
                                "text-base font-semibold text-slate-100"
                            )
                            ui.label("JPG / JPEG / PNG • Max 10 MB").classes("bv-badge-info")

                        async def handle_upload(e: UploadEventArguments) -> None:
                            raw_bytes = await e.file.read()
                            filename = e.file.name
                            _ingest_image_bytes(raw_bytes, filename)

                        def handle_rejected() -> None:
                            ui.notify(
                                "File rejected. Ensure it is JPG, JPEG, or PNG under 10 MB.",
                                type="negative",
                            )

                        uploader = (
                            ui.upload(
                                label="Drag & drop burn image here or click to browse",
                                auto_upload=True,
                                max_file_size=MAX_UPLOAD_SIZE_BYTES,
                                max_files=1,
                                on_upload=handle_upload,
                                on_rejected=handle_rejected,
                            )
                            .props('accept=".jpg,.jpeg,.png,image/jpeg,image/png" flat dark')
                            .classes("bv-upload w-full")
                        )

                        # Optional synthetic phantom loader for quick testing
                        with ui.row().classes("items-center justify-between w-full mt-3 pt-3 border-t border-slate-800/80 flex-wrap gap-2"):
                            ui.label("No sample file handy?").classes("text-xs text-slate-400")
                            with ui.row().classes("gap-2"):
                                ui.button(
                                    "Load Synthetic Phantom",
                                    icon="science",
                                    on_click=lambda: _load_phantom("blister"),
                                ).props("flat dense no-caps color=cyan-4")

                    # Preview & Validation Status Card
                    preview_container = ui.card().classes("bv-card p-5 w-full")

                    # Classifier & Execution Card
                    with ui.card().classes("bv-card p-5 w-full"):
                        ui.label("2. Classifier & Execution").classes(
                            "text-base font-semibold text-slate-100 mb-3"
                        )
                        model_options = {
                            key: meta["display_name"]
                            for key, meta in MODEL_REGISTRY.items()
                        }
                        model_select = ui.select(
                            options=model_options,
                            value=session.selected_model_key,
                            label="Select Machine Learning Classifier",
                        ).props("outlined dark").classes("w-full")

                        model_status_label = ui.label("").classes("text-xs text-slate-400 mt-2")

                        def update_model_status(key: str) -> None:
                            session.selected_model_key = key
                            _, msg = prediction_service.is_live_ready(key)
                            model_status_label.set_text(msg)

                        model_select.on_value_change(lambda e: update_model_status(e.value))
                        update_model_status(session.selected_model_key)

                        spinner_row = ui.row().classes("items-center gap-2 mt-3 hidden")
                        with spinner_row:
                            ui.spinner("dots", size="md", color="cyan")
                            ui.label("Running 12-stage DIP pipeline & classifier...").classes(
                                "text-xs text-cyan-300"
                            )

                        with ui.row().classes("w-full gap-3 mt-4"):
                            analyze_btn = ui.button(
                                "Analyze Image",
                                icon="play_arrow",
                                on_click=lambda: run_analysis(),
                            ).props("unelevated no-caps").classes("flex-1").style(
                                "background: linear-gradient(135deg, #2563eb, #06b6d4); "
                                "color: white; border-radius: 10px; font-weight: 600; height: 42px;"
                            )
                            reset_btn = ui.button(
                                "Reset",
                                icon="restart_alt",
                                on_click=lambda: reset_all(),
                            ).props("outline no-caps color=grey-4").style(
                                "border-radius: 10px; height: 42px;"
                            )

                # RIGHT COLUMN: Classification Output & Clinical Interpretation
                result_container = ui.column().classes("lg:col-span-7 w-full gap-5")

            def _load_phantom(variant: str) -> None:
                raw_bytes, filename = generate_synthetic_test_image(variant=variant)
                _ingest_image_bytes(raw_bytes, filename)
                ui.notify(f"Loaded non-clinical synthetic phantom '{filename}'.", type="info")

            def _ingest_image_bytes(raw_bytes: bytes, filename: str) -> None:
                validation = image_processor.validate_image_bytes(raw_bytes, filename)
                session.validation = validation
                if not validation.is_valid:
                    session.uploaded_bytes = None
                    session.uploaded_filename = ""
                    session.processed_bundle = None
                    session.feature_result = None
                    session.prediction_result = None
                    ui.notify(validation.error_message, type="negative")
                    render_preview()
                    render_results()
                    return

                session.uploaded_bytes = raw_bytes
                session.uploaded_filename = filename
                session.processed_bundle = None
                session.feature_result = None
                session.prediction_result = None
                ui.notify(
                    f"Validated '{filename}' ({validation.width}x{validation.height}px).",
                    type="positive",
                )
                render_preview()
                render_results()

            async def run_analysis() -> None:
                if session.uploaded_bytes is None or not (
                    session.validation and session.validation.is_valid
                ):
                    ui.notify("Please upload a valid JPG, JPEG, or PNG image first.", type="warning")
                    return

                analyze_btn.disable()
                reset_btn.disable()
                spinner_row.classes(remove="hidden")
                try:
                    result = await run.io_bound(
                        prediction_service.predict,
                        session.uploaded_bytes,
                        session.uploaded_filename,
                        session.selected_model_key,
                    )
                    session.record_prediction(result)
                    ui.notify(
                        f"Analysis complete ({'DEMO MODE' if result.is_demo else 'LIVE MODEL'}): "
                        f"{result.predicted_class}",
                        type="info" if result.is_demo else "positive",
                    )
                except Exception as exc:  # noqa: BLE001
                    ui.notify(f"Analysis failed: {exc}", type="negative")
                finally:
                    spinner_row.classes(add="hidden")
                    analyze_btn.enable()
                    reset_btn.enable()
                    render_results()

            def reset_all() -> None:
                session.reset_analysis()
                uploader.reset()
                ui.notify("Analysis workspace reset.", type="info")
                render_preview()
                render_results()

            def render_preview() -> None:
                preview_container.clear()
                with preview_container:
                    ui.label("Image Preview & Validation").classes(
                        "text-base font-semibold text-slate-100 mb-3"
                    )
                    if session.validation is None:
                        with ui.column().classes("items-center justify-center py-8 text-center w-full"):
                            ui.icon("add_photo_alternate").classes("text-4xl text-slate-600 mb-2")
                            ui.label("No image uploaded yet.").classes("text-sm text-slate-400")
                        return

                    if not session.validation.is_valid:
                        with ui.row().classes("items-center gap-2 text-rose-400"):
                            ui.icon("error_outline").classes("text-xl")
                            ui.label(session.validation.error_message).classes("text-xs")
                        return

                    assert session.uploaded_bytes is not None
                    rgb_img = image_processor.decode_bytes_to_rgb(session.uploaded_bytes)
                    data_url = encode_rgb_to_data_url(rgb_img)

                    with ui.element("div").classes("bv-image-frame w-full p-2 flex justify-center"):
                        ui.image(data_url).classes("w-full max-h-64 object-contain rounded-lg")

                    v = session.validation
                    size_kb = v.file_size_bytes / 1024.0
                    with ui.row().classes("items-center justify-between w-full mt-3 flex-wrap gap-2"):
                        with ui.row().classes("items-center gap-1.5 text-emerald-400"):
                            ui.icon("verified").classes("text-base")
                            ui.label("Valid Image").classes("text-xs font-semibold")
                        ui.label(
                            f"{session.uploaded_filename} • {v.width}x{v.height}px • {v.format_name} • {size_kb:.1f} KB"
                        ).classes("text-xs text-slate-400")

            def render_results() -> None:
                result_container.clear()
                res: PredictionResult | None = session.prediction_result

                with result_container:
                    if res is None:
                        with ui.card().classes("bv-card p-8 w-full items-center text-center"):
                            ui.icon("troubleshoot").classes("text-5xl text-cyan-400 mb-3")
                            ui.label("Ready for Burn Severity Analysis").classes(
                                "text-xl font-semibold text-slate-100"
                            )
                            ui.label(
                                "Upload a JPG/PNG image on the left, select one of the four classical ML "
                                "classifiers, and click Analyze Image to run preprocessing, segmentation, "
                                "and classification."
                            ).classes("text-sm text-slate-400 max-w-lg mt-1")
                        render_medical_disclaimer(compact=False)
                        return

                    cls_meta = CLASS_METADATA[res.predicted_class]

                    # Result Hero Card
                    with ui.card().classes("bv-card-accent p-6 w-full"):
                        with ui.row().classes("items-center justify-between w-full flex-wrap gap-3 mb-4"):
                            ui.label("Classification Result").classes(
                                "text-sm font-semibold uppercase tracking-wider text-slate-400"
                            )
                            render_mode_badge(
                                is_demo=res.is_demo,
                                label_override="DEMO SIMULATION" if res.is_demo else "LIVE ML PREDICTION",
                            )

                        with ui.row().classes("items-center gap-4 flex-wrap"):
                            with ui.element("div").style(
                                f"background: {cls_meta['badge_bg']}; border: 1px solid {cls_meta['color']}66; "
                                "border-radius: 14px; padding: 14px 18px;"
                            ):
                                ui.label("Predicted Burn Category").classes(
                                    "text-[11px] uppercase tracking-wider text-slate-400"
                                )
                                ui.label(res.predicted_class).style(
                                    f"color: {cls_meta['color']};"
                                ).classes("text-2xl sm:text-3xl font-bold mt-0.5")
                                ui.label(cls_meta["clinical_layer"]).classes(
                                    "text-xs text-slate-300 mt-1"
                                )

                        ui.label(cls_meta["description"]).classes(
                            "text-sm text-slate-300 mt-4 leading-relaxed"
                        )

                        # Confidence Display (ONLY shown when real model supports probabilities)
                        with ui.card().classes("bv-card p-4 w-full mt-4"):
                            with ui.row().classes("items-center justify-between w-full flex-wrap gap-2"):
                                ui.label("Model Confidence & Metadata").classes(
                                    "text-xs font-semibold uppercase tracking-wider text-slate-400"
                                )
                                ui.label(f"Classifier: {res.model_name} • {res.timestamp}").classes(
                                    "text-xs text-slate-400"
                                )

                            if res.confidence is not None and res.class_probabilities is not None:
                                ui.label(f"Predicted Confidence: {res.confidence:.2f}%").classes(
                                    "text-lg font-bold text-emerald-400 mt-2"
                                )
                                for cls_name, prob in res.class_probabilities.items():
                                    with ui.row().classes("items-center justify-between w-full mt-2"):
                                        ui.label(cls_name).classes("text-xs text-slate-300")
                                        ui.label(f"{prob:.2f}%").classes("text-xs font-mono text-cyan-300")
                                    ui.linear_progress(value=prob / 100.0, show_value=False).props(
                                        "color=cyan rounded"
                                    )
                            else:
                                ui.label(
                                    "Confidence Score: Not Displayed in DEMO MODE"
                                ).classes("text-sm font-semibold text-amber-300 mt-2")
                                ui.label(res.status_note).classes(
                                    "text-xs text-slate-400 mt-1 leading-relaxed"
                                )

                    # Quick Visual Comparison: Original vs Final Lesion Segmentation
                    with ui.card().classes("bv-card p-5 w-full"):
                        with ui.row().classes("items-center justify-between w-full mb-3 flex-wrap gap-2"):
                            ui.label("Segmentation Preview (DIP Pipeline Output)").classes(
                                "text-base font-semibold text-slate-100"
                            )
                            with ui.row().classes("gap-2"):
                                ui.button(
                                    "View All 12 Stages",
                                    icon="tune",
                                    on_click=lambda: ui.navigate.to("/processing"),
                                ).props("outline dense no-caps color=cyan-4")
                                ui.button(
                                    "Inspect 46 Features",
                                    icon="analytics",
                                    on_click=lambda: ui.navigate.to("/features"),
                                ).props("outline dense no-caps color=sky-4")

                        orig_stage = res.processed_bundle.stages[0]
                        seg_stage = res.processed_bundle.stages[-1]
                        with ui.grid(columns=2).classes("w-full gap-4 grid-cols-1 sm:grid-cols-2"):
                            for stage in (orig_stage, seg_stage):
                                with ui.column().classes("gap-1"):
                                    ui.label(f"{stage.index:02d}. {stage.title}").classes(
                                        "text-xs font-semibold text-slate-300"
                                    )
                                    with ui.element("div").classes("bv-image-frame w-full p-1"):
                                        ui.image(stage.image_data_url).classes(
                                            "w-full h-48 object-contain rounded"
                                        )
                                    ui.label(stage.parameters).classes(
                                        "text-[11px] text-cyan-400 font-mono"
                                    )

                    render_medical_disclaimer(compact=False)

            render_preview()
            render_results()
