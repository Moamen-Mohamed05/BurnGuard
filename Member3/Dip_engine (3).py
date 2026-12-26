"""
dip_engine.py (Member 3): Chain Code + Shape Number + GLCM + Feature Fusion.

Inputs: member1_color_prep.py (and optional edges_morph.py for reference).
Outputs: member3_outputs/final_features_46.csv and member3_outputs/seven_images/.
"""
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix
from tqdm import tqdm

# Resolve script directory and prepend to sys.path for peer module imports
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
MEMBER1_DIR = BASE_DIR.parent / "member1"
if MEMBER1_DIR.exists():
    sys.path.insert(0, str(MEMBER1_DIR))

import member1_color_prep as m1  # Member 1 preprocessing and color features

# Raw dataset root: prefer full dataset, fall back to bundled sample split
DATASET_ROOT = Path(r"B:\BurnGuard-main\skin burn dataset")
if not DATASET_ROOT.exists():
    DATASET_ROOT = BASE_DIR / "sample" / "sample"

OUTPUT_DIR = BASE_DIR / "member3_outputs"
SPLITS = ["train", "valid", "test"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# Save 7-stage images for up to 300 total samples across train and valid
SAVE_SPLITS = {"train", "valid"}
MAX_SAVED_IMAGES = 300

# ---------------------- Feature column names (fixed order) ----------------------
M2_NAMES = ["edge_density", "mean_edge_strength", "orientation_ratio"]
SHAPE_NAMES = [f"chain_dir_{i}" for i in range(8)] + [
    "sn_straight",
    "sn_left",
    "sn_right",
    "sn_entropy",
]
ANGLES = [0, -np.pi / 4, -np.pi / 2, -3 * np.pi / 4]  # 0, 45, 90, 135 degrees
PROPS = ["contrast", "homogeneity", "entropy", "energy"]
TEXTURE_NAMES = [f"glcm_{p}_{a}" for p in PROPS for a in (0, 45, 90, 135)]
FEATURE_COLUMNS = list(m1.FEATURE_NAMES) + M2_NAMES + SHAPE_NAMES + TEXTURE_NAMES
assert len(FEATURE_COLUMNS) == 46

# 8-connectivity Freeman direction lookup table
direction_to_code = {
    (1, 0): 0,
    (1, -1): 1,
    (0, -1): 2,
    (-1, -1): 3,
    (-1, 0): 4,
    (-1, 1): 5,
    (0, 1): 6,
    (1, 1): 7,
}


# ---------------------- Member 2 Adapter ----------------------
def _enhance_with_member1(image_path):
    """Run Member 1 preprocessing and return enhanced BGR image."""
    if hasattr(m1, "process_image"):
        enhanced_image, _ = m1.process_image(str(image_path))
        return enhanced_image
    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError(f"Cannot read image: {image_path}")
    resized = cv2.resize(original, m1.IMG_SIZE)
    if hasattr(m1, "preprocess_image"):
        return m1.preprocess_image(resized)
    return resized


def extract_edge_features(image_path):
    """Compute Member 2 edge/morphology features and stage maps without importing top-level script."""
    enhanced = _enhance_with_member1(image_path)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    # 1) Canny edge detection
    canny = cv2.Canny(gray, 100, 200)

    # 2) Sobel gradient magnitude and orientation balance
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
    sobel = cv2.normalize(sobel_magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # 3) Otsu thresholding
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 4) Morphological opening and closing
    kernel = np.ones((3, 3), np.uint8)
    opening = cv2.morphologyEx(otsu, cv2.MORPH_OPEN, kernel, iterations=1)
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, kernel, iterations=1)

    # 5) Edge descriptors
    edge_density = float(np.count_nonzero(canny) / canny.size)
    mean_edge_strength = float(np.mean(sobel_magnitude))
    mean_gx = float(np.mean(np.abs(sobel_x)))
    mean_gy = float(np.mean(np.abs(sobel_y)))
    orientation_ratio = float(mean_gx / (mean_gy + 1e-8))

    edge_feats = {
        "edge_density": edge_density,
        "mean_edge_strength": mean_edge_strength,
        "orientation_ratio": orientation_ratio,
    }
    stages = {
        "enhanced": enhanced,
        "canny": canny,
        "sobel": sobel,
        "otsu": otsu,
        "opening": opening,
        "closing": closing,
    }
    return edge_feats, stages


# ---------------------- Chain Code & Shape Number ----------------------
def eight_direction_chain_code(contour):
    """Compute the 8-direction Freeman chain code along a closed contour."""
    points = contour[:, 0, :]
    if len(points) < 2:
        return []
    if cv2.contourArea(contour, oriented=True) < 0:  # Reverse clockwise contour
        points = points[::-1]
    closed_points = np.vstack([points, points[:1]])
    steps = np.diff(closed_points, axis=0)
    return [
        direction_to_code[(int(dx), int(dy))]
        for dx, dy in steps
        if (int(dx), int(dy)) in direction_to_code
    ]


def normalize_chain_code(code):
    """Return the lexicographically smallest circular shift of a chain code."""
    return min((code[i:] + code[:i] for i in range(len(code))), default=[])


def differential_chain_code(code, connectivity=8):
    """Compute first-difference rotation-invariant chain code."""
    return [(code[i] - code[i - 1]) % connectivity for i in range(len(code))]


def shape_number(code, connectivity=8):
    """Compute the normalized differential chain code (shape number)."""
    return normalize_chain_code(differential_chain_code(code, connectivity))


def fix_mask(mask):
    """Invert mask if border pixels indicate background was segmented as foreground."""
    border = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return cv2.bitwise_not(mask) if np.mean(border > 0) > 0.5 else mask


def shape_features(mask):
    """Extract 12 shape features: 8 chain-code ratios + 4 shape-number metrics."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return [0.0] * 12
    code = eight_direction_chain_code(max(contours, key=cv2.contourArea))
    if not code:
        return [0.0] * 12
    chain_hist = np.bincount(code, minlength=8) / len(code)
    p = np.bincount(shape_number(code), minlength=8) / len(code)
    entropy = -np.sum(p[p > 0] * np.log(p[p > 0]))
    return [*chain_hist, p[0], p[1:4].sum(), p[5:8].sum(), entropy]


# ---------------------- GLCM Texture (Manual) ----------------------
def quantize_image(image, levels=8):
    """Quantize grayscale intensity image into discrete gray levels."""
    return (image.astype(np.uint16) * levels // 256).astype(np.uint8)


def texture_glcm(image, levels):
    """Compute unnormalized symmetric GLCM across configured angles."""
    return graycomatrix(
        image,
        distances=[1],
        angles=ANGLES,
        levels=levels,
        symmetric=True,
        normed=False,
    )


def glcm_props_manual(glcm):
    """Compute contrast, homogeneity, entropy, and energy manually per angle."""
    levels = glcm.shape[0]
    i = np.arange(levels, dtype=np.float64)[:, None, None, None]
    j = np.arange(levels, dtype=np.float64)[None, :, None, None]

    diff_sq = (i - j) ** 2
    contrast = np.sum(diff_sq * glcm, axis=(0, 1))[0]
    homogeneity = np.sum(glcm / (1.0 + diff_sq), axis=(0, 1))[0]
    energy = np.sum(glcm ** 2, axis=(0, 1))[0]

    safe_p = np.where(glcm > 0.0, glcm, 1.0)
    entropy = -np.sum(np.where(glcm > 0.0, glcm * np.log(safe_p), 0.0), axis=(0, 1))[0]

    return {
        "contrast": contrast,
        "homogeneity": homogeneity,
        "entropy": entropy,
        "energy": energy,
    }


def texture_features(gray, mask, levels=8):
    """Extract 16 masked GLCM texture features over the burn region manually."""
    q = quantize_image(gray, levels) + 1
    if np.any(mask):
        q[mask == 0] = 0  # Exclude non-burn background pixels

    glcm = texture_glcm(q, levels + 1)[1:, 1:, :, :].astype(np.float64)
    total = glcm.sum(axis=(0, 1), keepdims=True)
    glcm = np.divide(glcm, total, out=np.zeros_like(glcm), where=total > 0)

    values = glcm_props_manual(glcm)
    return [float(v) for p in PROPS for v in values[p]]


# ---------------------- Fusion & Pipeline ----------------------
def process_single_image_for_app(image_path):
    """Process one image into a 46-feature dict and 7 pipeline stage images."""
    original = cv2.imread(str(image_path))
    if original is None:
        raise ValueError(f"Cannot read image: {image_path}")

    edge_feats, stages = extract_edge_features(image_path)  # Member 2 outputs
    enhanced = stages["enhanced"]  # Member 1 enhanced BGR image
    color_feats = m1.extract_features(enhanced)  # 15 Member 1 color features
    mask = fix_mask(stages["closing"])  # Normalized binary burn mask
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

    values = [
        *color_feats,
        *(edge_feats[n] for n in M2_NAMES),
        *shape_features(mask),
        *texture_features(gray, mask),
    ]
    assert len(values) == 46
    features = {name: float(v) for name, v in zip(FEATURE_COLUMNS, values)}

    images = {
        "original": cv2.resize(original, m1.IMG_SIZE),
        "enhanced": enhanced,
        "canny": stages["canny"],
        "sobel": stages["sobel"],
        "otsu": stages["otsu"],
        "opening": stages["opening"],
        "closing": mask,
    }
    return features, images


def clean_label(name):
    """Normalize burn-degree folder names (e.g., 3nd -> 3rd degree)."""
    found = re.search(r"[123]", name)
    return {"1": "1st", "2": "2nd", "3": "3rd"}[found.group()] + " degree" if found else name


def save_seven_images(images, folder):
    """Write all 7 pipeline stage images for a sample to disk."""
    folder.mkdir(parents=True, exist_ok=True)
    for i, (name, img) in enumerate(images.items(), 1):
        if not cv2.imwrite(str(folder / f"img{i}_{name}.png"), img):
            raise OSError(f"Could not save images in: {folder}")


def run_member3():
    """Run batch feature extraction across dataset splits and export CSV/images."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = OUTPUT_DIR / "final_features_46.csv"
    open(csv_path, "a").close()  # Fail early if CSV is locked (e.g., open in Excel)

    rows, failed = [], []
    saved_count = 0
    for split in SPLITS:
        split_dir = DATASET_ROOT / split
        if not split_dir.exists():
            continue
        paths = [
            p
            for p in sorted(split_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]
        for path in tqdm(paths, desc=split):
            try:
                features, images = process_single_image_for_app(path)
            except Exception as error:
                failed.append({"path": str(path), "error": str(error)})
                continue
            parts = path.relative_to(split_dir).parts
            label = clean_label(parts[0]) if len(parts) > 1 else "unlabeled"
            rows.append({"split": split, "label": label, "filename": path.name, **features})

            if split in SAVE_SPLITS and saved_count < MAX_SAVED_IMAGES:
                save_seven_images(images, OUTPUT_DIR / "seven_images" / split / label / path.stem)
                saved_count += 1

    if failed:
        pd.DataFrame(failed).to_csv(OUTPUT_DIR / "failed.csv", index=False)
        print(f"Failed: {len(failed)} (first: {failed[0]['error']})")
    if not rows:
        raise FileNotFoundError(f"No images processed from: {DATASET_ROOT}")

    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    print("Processed images:", len(rows))
    print("Saved 7-image samples:", saved_count)
    print("Splits processed:", sorted({r["split"] for r in rows}))
    print("Member 1 features:", len(m1.FEATURE_NAMES))
    print("Member 2 features:", len(M2_NAMES))
    print("Member 3 features:", len(SHAPE_NAMES) + len(TEXTURE_NAMES))
    print("Total features:", len(FEATURE_COLUMNS))
    print("CSV saved at:", csv_path)
    print("Seven images saved at:", OUTPUT_DIR / "seven_images")


if __name__ == "__main__":
    run_member3()