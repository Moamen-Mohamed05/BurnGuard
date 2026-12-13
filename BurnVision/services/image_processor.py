"""Traditional Digital Image Processing (DIP) pipeline using OpenCV and NumPy.

Implements the 12-stage visualization and lesion segmentation pipeline:
1. Original Image
2. Median Filtering
3. Gaussian Filtering
4. CIE Lab Transformation
5. HSV Transformation
6. CLAHE Enhancement
7. Otsu Thresholding
8. Morphological Opening
9. Morphological Closing
10. Sobel Edge Detection
11. Canny Edge Detection
12. Final Lesion Segmentation
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from config import (
    ALLOWED_EXTENSIONS,
    MAX_UPLOAD_SIZE_BYTES,
    MAX_UPLOAD_SIZE_MB,
    MIN_IMAGE_DIMENSION,
    PREPROCESS_TARGET_SIZE,
)


@dataclass(frozen=True)
class ProcessingStage:
    """Represents a single stage in the DIP visualization pipeline."""

    index: int
    key: str
    title: str
    category: str
    explanation: str
    parameters: str
    implemented: bool
    image_data_url: str


@dataclass
class ValidationResult:
    """Outcome of validating an uploaded image file."""

    is_valid: bool
    error_message: str = ""
    width: int = 0
    height: int = 0
    channels: int = 0
    format_name: str = ""
    file_size_bytes: int = 0


@dataclass
class ProcessedImageBundle:
    """Container holding the normalized image, lesion mask, and all 12 DIP stages."""

    filename: str
    original_rgb: np.ndarray
    resized_rgb: np.ndarray
    lesion_mask: np.ndarray
    stages: list[ProcessingStage]
    image_stats: dict[str, Any]


def encode_rgb_to_data_url(image_rgb: np.ndarray) -> str:
    """Convert an RGB uint8 NumPy array into a base64 PNG data URL for NiceGUI display."""
    pil_image = Image.fromarray(image_rgb.astype(np.uint8))
    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def encode_gray_to_data_url(image_gray: np.ndarray) -> str:
    """Convert a single-channel grayscale uint8 array into an RGB PNG data URL."""
    rgb = cv2.cvtColor(image_gray.astype(np.uint8), cv2.COLOR_GRAY2RGB)
    return encode_rgb_to_data_url(rgb)


class ImageProcessor:
    """Handles image validation, preprocessing, and 12-stage DIP visualization."""

    def __init__(self, target_size: tuple[int, int] = PREPROCESS_TARGET_SIZE) -> None:
        self.target_size = target_size

    def validate_image_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
    ) -> ValidationResult:
        """Validate extension, file size, decode integrity, and minimum resolution."""
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            return ValidationResult(
                is_valid=False,
                error_message=(
                    f"Unsupported file format '{ext or 'unknown'}'. "
                    f"Please upload a JPG, JPEG, or PNG image."
                ),
            )

        file_size = len(raw_bytes)
        if file_size == 0:
            return ValidationResult(
                is_valid=False,
                error_message="Uploaded file is empty.",
            )

        if file_size > MAX_UPLOAD_SIZE_BYTES:
            return ValidationResult(
                is_valid=False,
                error_message=(
                    f"File exceeds the {MAX_UPLOAD_SIZE_MB} MB limit "
                    f"({file_size / (1024 * 1024):.2f} MB)."
                ),
            )

        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                img.verify()
            with Image.open(BytesIO(raw_bytes)) as img:
                rgb_img = img.convert("RGB")
                width, height = rgb_img.size
                fmt = img.format or ext.lstrip(".").upper()
        except (UnidentifiedImageError, OSError, ValueError):
            return ValidationResult(
                is_valid=False,
                error_message="Unable to decode image. The file may be corrupted.",
            )

        if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
            return ValidationResult(
                is_valid=False,
                error_message=(
                    f"Image resolution ({width}x{height}) is too small. "
                    f"Minimum required size is {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION}px."
                ),
            )

        return ValidationResult(
            is_valid=True,
            width=width,
            height=height,
            channels=3,
            format_name=fmt,
            file_size_bytes=file_size,
        )

    def decode_bytes_to_rgb(self, raw_bytes: bytes) -> np.ndarray:
        """Decode raw image bytes to an RGB uint8 NumPy array."""
        with Image.open(BytesIO(raw_bytes)) as img:
            return np.array(img.convert("RGB"), dtype=np.uint8)

    def run_pipeline(
        self,
        raw_bytes: bytes,
        filename: str,
    ) -> ProcessedImageBundle:
        """Execute the 12-stage traditional DIP pipeline on an uploaded image."""
        original_rgb = self.decode_bytes_to_rgb(raw_bytes)
        resized_rgb = cv2.resize(
            original_rgb,
            self.target_size,
            interpolation=cv2.INTER_AREA,
        )
        resized_bgr = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR)

        # Stage 2: Median Filtering (impulse/salt-and-pepper noise reduction)
        median_bgr = cv2.medianBlur(resized_bgr, 5)
        median_rgb = cv2.cvtColor(median_bgr, cv2.COLOR_BGR2RGB)

        # Stage 3: Gaussian Filtering (high-frequency noise smoothing)
        gaussian_bgr = cv2.GaussianBlur(median_bgr, (5, 5), sigmaX=1.0)
        gaussian_rgb = cv2.cvtColor(gaussian_bgr, cv2.COLOR_BGR2RGB)

        # Stage 4: CIE Lab Transformation (separates lightness L* from a*/b* chromaticity)
        lab_img = cv2.cvtColor(gaussian_bgr, cv2.COLOR_BGR2LAB)
        lab_vis_rgb = self._build_channel_triptych(
            lab_img,
            labels=("L*", "a*", "b*"),
            colormaps=(cv2.COLORMAP_BONE, cv2.COLORMAP_JET, cv2.COLORMAP_VIRIDIS),
        )

        # Stage 5: HSV Transformation (separates Hue, Saturation, and Value)
        hsv_img = cv2.cvtColor(gaussian_bgr, cv2.COLOR_BGR2HSV)
        hsv_vis_rgb = self._build_channel_triptych(
            hsv_img,
            labels=("H", "S", "V"),
            colormaps=(cv2.COLORMAP_HSV, cv2.COLORMAP_OCEAN, cv2.COLORMAP_BONE),
        )

        # Stage 6: CLAHE Contrast Enhancement on L* channel of CIE Lab
        l_chan, a_chan, b_chan = cv2.split(lab_img)
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_clahe = clahe.apply(l_chan)
        lab_clahe = cv2.merge((l_clahe, a_chan, b_chan))
        clahe_bgr = cv2.cvtColor(lab_clahe, cv2.COLOR_LAB2BGR)
        clahe_rgb = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2RGB)

        # Stage 7: Otsu Thresholding on enhanced a* / redness saliency map
        # Burn lesions typically show distinct chromatic shifts in a* and saturation.
        a_enhanced = lab_clahe[:, :, 1]
        s_chan = hsv_img[:, :, 1]
        saliency = cv2.addWeighted(a_enhanced, 0.65, s_chan, 0.35, 0)
        saliency_blur = cv2.GaussianBlur(saliency, (5, 5), 0)
        otsu_thresh_val, otsu_mask = cv2.threshold(
            saliency_blur,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )

        # Stage 8: Morphological Opening (removes isolated small foreground noise)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        opened_mask = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # Stage 9: Morphological Closing (fills small internal holes and gaps)
        closed_mask = cv2.morphologyEx(opened_mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        # Keep largest connected region if non-empty to stabilize segmentation visualization
        final_mask = self._keep_significant_regions(closed_mask)

        # Stage 10: Sobel Edge Detection (gradient magnitude across X and Y)
        gray_clahe = cv2.cvtColor(clahe_bgr, cv2.COLOR_BGR2GRAY)
        sobel_x = cv2.Sobel(gray_clahe, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray_clahe, cv2.CV_64F, 0, 1, ksize=3)
        sobel_mag = cv2.magnitude(sobel_x, sobel_y)
        sobel_u8 = cv2.normalize(sobel_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

        # Stage 11: Canny Edge Detection (hysteresis edge map with median-guided thresholds)
        med_intensity = float(np.median(gray_clahe))
        canny_low = int(max(20, 0.66 * med_intensity))
        canny_high = int(min(255, max(canny_low + 30, 1.33 * med_intensity)))
        canny_edges = cv2.Canny(gray_clahe, canny_low, canny_high)

        # Stage 12: Final Lesion Segmentation (contour overlay + darkened background)
        segmented_rgb = self._render_segmentation_overlay(clahe_rgb, final_mask)

        mask_area_pct = float(np.count_nonzero(final_mask) / final_mask.size * 100.0)
        contours, _ = cv2.findContours(
            final_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        stages = [
            ProcessingStage(
                index=1,
                key="original",
                title="Original Image",
                category="Input",
                explanation=(
                    "Normalized RGB input resized to standard pipeline resolution while "
                    "preserving original aspect characteristics for downstream comparison."
                ),
                parameters=f"Target: {self.target_size[0]}x{self.target_size[1]} RGB",
                implemented=True,
                image_data_url=encode_rgb_to_data_url(resized_rgb),
            ),
            ProcessingStage(
                index=2,
                key="median",
                title="Median Filtering",
                category="Noise Reduction",
                explanation=(
                    "Non-linear spatial filter that replaces each pixel with the neighborhood "
                    "median, removing impulse noise and specular artifacts while preserving edges."
                ),
                parameters="Kernel size: 5x5",
                implemented=True,
                image_data_url=encode_rgb_to_data_url(median_rgb),
            ),
            ProcessingStage(
                index=3,
                key="gaussian",
                title="Gaussian Filtering",
                category="Smoothing",
                explanation=(
                    "Applies weighted Gaussian smoothing to suppress residual high-frequency "
                    "sensor noise prior to color-space transformation and gradient computation."
                ),
                parameters="Kernel: 5x5, SigmaX: 1.0",
                implemented=True,
                image_data_url=encode_rgb_to_data_url(gaussian_rgb),
            ),
            ProcessingStage(
                index=4,
                key="lab",
                title="CIE Lab Transformation",
                category="Color Space",
                explanation=(
                    "Converts RGB to perceptually uniform CIE Lab (L* lightness, a* green-red, "
                    "b* blue-yellow). Displayed as L* | a* | b* channel strips for inspection."
                ),
                parameters="Channels: L* (Bone), a* (Jet), b* (Viridis)",
                implemented=True,
                image_data_url=encode_rgb_to_data_url(lab_vis_rgb),
            ),
            ProcessingStage(
                index=5,
                key="hsv",
                title="HSV Transformation",
                category="Color Space",
                explanation=(
                    "Decouples chromatic Hue and Saturation from illumination Value (V), helping "
                    "isolate erythema and tissue discoloration under varying lighting."
                ),
                parameters="Channels: H (Hue), S (Saturation), V (Value)",
                implemented=True,
                image_data_url=encode_rgb_to_data_url(hsv_vis_rgb),
            ),
            ProcessingStage(
                index=6,
                key="clahe",
                title="CLAHE Enhancement",
                category="Contrast",
                explanation=(
                    "Contrast Limited Adaptive Histogram Equalization applied strictly to the L* "
                    "luminance channel to boost local lesion boundary contrast without color shift."
                ),
                parameters="Clip limit: 2.5, Tile grid: 8x8",
                implemented=True,
                image_data_url=encode_rgb_to_data_url(clahe_rgb),
            ),
            ProcessingStage(
                index=7,
                key="otsu",
                title="Otsu Thresholding",
                category="Segmentation",
                explanation=(
                    "Automatically selects an optimal global threshold by minimizing intra-class "
                    "intensity variance on a chromatic saliency map (a* + Saturation)."
                ),
                parameters=f"Computed Otsu threshold: {otsu_thresh_val:.1f}",
                implemented=True,
                image_data_url=encode_gray_to_data_url(otsu_mask),
            ),
            ProcessingStage(
                index=8,
                key="opening",
                title="Morphological Opening",
                category="Morphology",
                explanation=(
                    "Erosion followed by dilation using an elliptical structuring element to eliminate "
                    "isolated background specks and thin noise artifacts."
                ),
                parameters="Elliptical kernel: 5x5, 1 iteration",
                implemented=True,
                image_data_url=encode_gray_to_data_url(opened_mask),
            ),
            ProcessingStage(
                index=9,
                key="closing",
                title="Morphological Closing",
                category="Morphology",
                explanation=(
                    "Dilation followed by erosion to bridge small boundary discontinuities and "
                    "fill internal gaps inside the candidate burn region."
                ),
                parameters="Elliptical kernel: 5x5, 2 iterations",
                implemented=True,
                image_data_url=encode_gray_to_data_url(closed_mask),
            ),
            ProcessingStage(
                index=10,
                key="sobel",
                title="Sobel Edge Detection",
                category="Edge & Gradient",
                explanation=(
                    "Computes first-order spatial gradient magnitude across horizontal and vertical "
                    "directions to highlight sharp tissue transitions and blistering borders."
                ),
                parameters="3x3 Sobel X & Y magnitude",
                implemented=True,
                image_data_url=encode_gray_to_data_url(sobel_u8),
            ),
            ProcessingStage(
                index=11,
                key="canny",
                title="Canny Edge Detection",
                category="Edge & Gradient",
                explanation=(
                    "Multi-stage edge detector using non-maximum suppression and dual-threshold "
                    "hysteresis to extract clean structural contours."
                ),
                parameters=f"Thresholds: low={canny_low}, high={canny_high}",
                implemented=True,
                image_data_url=encode_gray_to_data_url(canny_edges),
            ),
            ProcessingStage(
                index=12,
                key="segmentation",
                title="Final Lesion Segmentation",
                category="ROI Output",
                explanation=(
                    "Overlays the extracted lesion region-of-interest (ROI) contour onto the "
                    "CLAHE-enhanced image, dimming non-lesion background pixels for downstream feature extraction."
                ),
                parameters=(
                    f"ROI coverage: {mask_area_pct:.1f}% | Contours: {len(contours)}"
                ),
                implemented=True,
                image_data_url=encode_rgb_to_data_url(segmented_rgb),
            ),
        ]

        image_stats = {
            "original_resolution": f"{original_rgb.shape[1]}x{original_rgb.shape[0]}",
            "processed_resolution": f"{self.target_size[0]}x{self.target_size[1]}",
            "otsu_threshold": round(float(otsu_thresh_val), 2),
            "roi_area_percent": round(mask_area_pct, 2),
            "contour_count": len(contours),
            "canny_thresholds": (canny_low, canny_high),
        }

        return ProcessedImageBundle(
            filename=filename,
            original_rgb=original_rgb,
            resized_rgb=resized_rgb,
            lesion_mask=final_mask,
            stages=stages,
            image_stats=image_stats,
        )

    @staticmethod
    def _build_channel_triptych(
        img_3ch: np.ndarray,
        labels: tuple[str, str, str],
        colormaps: tuple[int, int, int],
    ) -> np.ndarray:
        """Render a 3-channel color space as a labeled side-by-side RGB composite."""
        h, w, _ = img_3ch.shape
        panel_w = w // 3
        panels: list[np.ndarray] = []
        for idx in range(3):
            chan = img_3ch[:, :, idx]
            chan_resized = cv2.resize(chan, (panel_w, h), interpolation=cv2.INTER_AREA)
            colored = cv2.applyColorMap(chan_resized, colormaps[idx])
            colored_rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
            cv2.rectangle(colored_rgb, (4, 4), (44, 24), (6, 13, 26), -1)
            cv2.putText(
                colored_rgb,
                labels[idx],
                (9, 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (56, 189, 248),
                1,
                cv2.LINE_AA,
            )
            panels.append(colored_rgb)

        combined = np.hstack(panels)
        if combined.shape[1] != w:
            combined = cv2.resize(combined, (w, h), interpolation=cv2.INTER_AREA)
        return combined

    @staticmethod
    def _keep_significant_regions(mask: np.ndarray) -> np.ndarray:
        """Filter out tiny connected components (<1.5% of image area) when larger regions exist."""
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_labels <= 1:
            return mask

        min_area = int(0.015 * mask.size)
        filtered = np.zeros_like(mask)
        for label_id in range(1, num_labels):
            area = int(stats[label_id, cv2.CC_STAT_AREA])
            if area >= min_area:
                filtered[labels == label_id] = 255

        if np.count_nonzero(filtered) == 0:
            # Fallback to single largest component if all were tiny
            areas = stats[1:, cv2.CC_STAT_AREA]
            if len(areas) > 0:
                largest_id = int(np.argmax(areas)) + 1
                filtered[labels == largest_id] = 255
        return filtered

    @staticmethod
    def _render_segmentation_overlay(
        base_rgb: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """Render final ROI mask overlay with cyan contours and dimmed background."""
        dimmed = (base_rgb.astype(np.float32) * 0.35).astype(np.uint8)
        overlay = np.where(mask[:, :, None] > 0, base_rgb, dimmed)
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (6, 182, 212), 2)
        return overlay
