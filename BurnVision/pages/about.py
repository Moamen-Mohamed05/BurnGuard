"""About, Computer Vision Methodology, and ML Integration Readiness page."""

from __future__ import annotations

from nicegui import ui

from components.layout import page_layout
from components.metric_cards import render_medical_disclaimer, render_page_header
from config import FEATURE_SCHEMA_FILENAME, MODELS_DIR, SCALER_FILENAME
from state import model_loader


def register() -> None:
    """Register the About & Methodology route at `/about`."""

    @ui.page("/about")
    def about_page() -> None:
        has_real_model = model_loader.has_any_real_model()
        artifacts = model_loader.list_all_models()
        _, scaler_loaded, scaler_msg = model_loader.get_scaler()
        schema_exists = (MODELS_DIR / FEATURE_SCHEMA_FILENAME).exists()

        with page_layout(page_title="About & Methodology", current_path="/about"):
            render_page_header(
                title="Methodology & System Architecture",
                subtitle="Interpretable Traditional Computer Vision & Classical Machine Learning Pipeline",
                icon="menu_book",
                is_demo=not has_real_model,
            )

            # Objectives & Traditional CV Approach
            with ui.grid(columns=12).classes("w-full gap-5 grid-cols-1 lg:grid-cols-12"):
                with ui.card().classes("bv-card-accent p-6 lg:col-span-6 w-full"):
                    ui.label("Project Objectives").classes("text-lg font-semibold text-slate-100 mb-2")
                    ui.label(
                        "BurnVision is designed to classify skin burn severity into First-degree, "
                        "Second-degree, and Third-degree burns without relying on black-box deep neural "
                        "networks. Every decision can be traced back to transparent image processing stages "
                        "and domain-grounded visual descriptors."
                    ).classes("text-sm text-slate-300 leading-relaxed")
                    with ui.column().classes("gap-2 mt-4"):
                        for bullet in [
                            "Lightweight execution suitable for standard CPU environments.",
                            "Full visual inspection of noise filtering, color spaces, morphology, and edges.",
                            "Structured 46-feature tabular representation for classical ML interpretability.",
                            "Modular separation between frontend UI, DIP pipeline, and trained ML artifacts.",
                        ]:
                            with ui.row().classes("items-center gap-2 no-wrap"):
                                ui.icon("check_circle").classes("text-cyan-400 text-base shrink-0")
                                ui.label(bullet).classes("text-xs text-slate-300")

                with ui.card().classes("bv-card p-6 lg:col-span-6 w-full"):
                    ui.label("Why Traditional Computer Vision?").classes(
                        "text-lg font-semibold text-slate-100 mb-2"
                    )
                    ui.label(
                        "Unlike end-to-end CNNs that require large labeled clinical datasets and GPU compute, "
                        "traditional DIP + classical ML combines domain knowledge in dermatological colorimetry, "
                        "boundary geometry, and surface texture with fast tabular classifiers."
                    ).classes("text-sm text-slate-300 leading-relaxed")
                    with ui.grid(columns=2).classes("w-full gap-3 mt-4 grid-cols-1 sm:grid-cols-2"):
                        for title, desc in [
                            ("Color Analysis", "CIE Lab (L*, a*, b*) & HSV capture erythema, blanching, and charring."),
                            ("Lesion Segmentation", "CLAHE + Otsu thresholding + Morphological Opening/Closing."),
                            ("Shape & Boundaries", "Sobel/Canny gradients plus Chain Code / Shape Number geometry."),
                            ("GLCM Texture", "Gray-Level Co-occurrence Matrix measures surface roughness & blistering."),
                        ]:
                            with ui.card().classes("bv-card p-3"):
                                ui.label(title).classes("text-xs font-semibold text-cyan-300")
                                ui.label(desc).classes("text-[11px] text-slate-400 mt-1 leading-snug")

            # Pipeline Step Breakdown
            with ui.card().classes("bv-card p-6 w-full"):
                ui.label("End-to-End Pipeline Stages").classes("text-lg font-semibold text-slate-100 mb-4")
                steps = [
                    ("1. Preprocessing", "Median & Gaussian filtering suppress salt-and-pepper noise and sensor grain."),
                    ("2. Color Spaces", "CIE Lab & HSV transformations decouple illumination from tissue chromaticity."),
                    ("3. Contrast & ROI", "CLAHE enhances local contrast before Otsu + morphology isolate the burn region."),
                    ("4. Edge & Shape", "Sobel, Canny, and Chain Code / Shape Number quantify lesion boundary complexity."),
                    ("5. Texture (GLCM)", "Extracts spatial gray-level co-occurrence descriptors across the segmented lesion."),
                    ("6. ML Classifiers", "46 features feed XGBoost, LightGBM, Decision Tree, or Logistic Regression."),
                ]
                with ui.grid(columns=3).classes("w-full gap-4 grid-cols-1 sm:grid-cols-2 lg:grid-cols-3"):
                    for title, body in steps:
                        with ui.card().classes("bv-card p-4"):
                            ui.label(title).classes("text-sm font-semibold text-sky-300")
                            ui.label(body).classes("text-xs text-slate-300 mt-1.5 leading-relaxed")

            # Live Integration Readiness Panel
            with ui.card().classes("bv-card p-6 w-full"):
                with ui.row().classes("items-center justify-between w-full mb-3 flex-wrap gap-2"):
                    with ui.column().classes("gap-0.5"):
                        ui.label("ML Model Integration Readiness").classes(
                            "text-lg font-semibold text-slate-100"
                        )
                        ui.label(
                            f"Scanning directory: {MODELS_DIR}"
                        ).classes("text-xs text-slate-400 font-mono")

                    def refresh_models() -> None:
                        model_loader.refresh()
                        ui.notify("Re-scanned models/ directory.", type="info")
                        ui.navigate.to("/about")

                    ui.button("Rescan models/", icon="refresh", on_click=refresh_models).props(
                        "outline dense no-caps color=cyan-4"
                    )

                status_rows = [
                    {
                        "artifact": art.filepath.name,
                        "role": f"{art.display_name} Classifier",
                        "status": "Detected" if art.is_available else "Missing (Demo Active)",
                    }
                    for art in artifacts
                ]
                status_rows.append(
                    {
                        "artifact": SCALER_FILENAME,
                        "role": "Feature Scaler / Transformer",
                        "status": "Detected" if scaler_loaded else f"Optional ({scaler_msg})",
                    }
                )
                status_rows.append(
                    {
                        "artifact": FEATURE_SCHEMA_FILENAME,
                        "role": "46-Feature Schema Definition",
                        "status": "Detected" if schema_exists else "Missing (Using Placeholder Slots)",
                    }
                )

                ui.table(
                    columns=[
                        {"name": "artifact", "label": "Expected File in models/", "field": "artifact", "align": "left"},
                        {"name": "role", "label": "Pipeline Component", "field": "role", "align": "left"},
                        {"name": "status", "label": "Status", "field": "status", "align": "right"},
                    ],
                    rows=status_rows,
                    row_key="artifact",
                ).classes("bv-table w-full").props("flat dense")

            # System Limitations & Disclaimer
            with ui.card().classes("bv-card p-6 w-full"):
                ui.label("System Limitations").classes("text-lg font-semibold text-slate-100 mb-2")
                for lim in [
                    "Traditional color/threshold segmentation is sensitive to extreme ambient lighting, shadows, and varied skin tones.",
                    "Handcrafted features cannot assess subcutaneous tissue depth beyond visible surface cues.",
                    "This web application does not perform clinical triage and must be evaluated strictly within an academic research setting.",
                ]:
                    with ui.row().classes("items-start gap-2 mt-1.5 no-wrap"):
                        ui.icon("warning_amber").classes("text-amber-400 text-base mt-0.5 shrink-0")
                        ui.label(lim).classes("text-xs text-slate-300 leading-relaxed")

            render_medical_disclaimer(compact=False)
