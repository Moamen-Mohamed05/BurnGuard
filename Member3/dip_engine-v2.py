import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# Set path to Member 1 script folder
MEMBER1_DIR = Path(r"C:\Users\hp\Desktop")

# Set path to Member 2 results folder containing CSVs and stage/preview images
MEMBER2_RESULTS_DIR = Path(r"C:\Users\hp\Desktop")

# Set root dataset folder containing train and valid subfolders
# Note: Change this to the full dataset path when running on the complete dataset
DATASET_ROOT = Path(r"C:\Users\hp\Desktop\sample\sample")
SPLITS_TO_PROCESS = ["train", "valid"]

# Set output directories for Member 3
OUTPUT_DIR = Path(__file__).resolve().parent / "member3_outputs"
IMAGES_DIR = OUTPUT_DIR / "seven_images"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Import Member 1 interface only
sys.path.insert(0, str(MEMBER1_DIR))
from member1_color_prep import FEATURE_NAMES as M1_FEATURE_NAMES, process_image

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _load_member2_dataframe(m2_results_dir):
    all_csv = m2_results_dir / "edges_morph_all.csv"
    if all_csv.exists():
        return pd.read_csv(all_csv)

    dfs = []
    for split in SPLITS_TO_PROCESS:
        p = m2_results_dir / f"edges_morph_{split}.csv"
        if p.exists():
            df_part = pd.read_csv(p)
            if "split" not in df_part.columns:
                df_part["split"] = split
            dfs.append(df_part)

    if dfs:
        return pd.concat(dfs, ignore_index=True)

    legacy_csv = m2_results_dir / "edges_morph_features.csv"
    if legacy_csv.exists():
        return pd.read_csv(legacy_csv)

    return None


def _find_stage_image(m2_results_dir, stage_name, image_stem, split_name):
    # Prioritize image-specific stage files to avoid reusing a single generic image across all samples
    candidate_paths = [
        m2_results_dir / f"{image_stem}_{stage_name}.png",
        m2_results_dir / "previews" / split_name / f"{image_stem}_{stage_name}.png",
        m2_results_dir / "previews" / f"{image_stem}_{stage_name}.png",
    ]
    for img_p in candidate_paths:
        if img_p.exists():
            return cv2.imread(str(img_p), cv2.IMREAD_UNCHANGED)
    return None


def _compute_fallback_stage(stage_name, gray):
    if stage_name == "canny":
        return cv2.Canny(gray, 100, 200)
    if stage_name == "sobel":
        gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        mag = cv2.magnitude(gx, gy)
        return cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Compute Otsu binary mask first so opening/closing operate on true binary foreground
    _, otsu_bin = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if stage_name == "otsu":
        return otsu_bin

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    if stage_name == "opening":
        return cv2.morphologyEx(otsu_bin, cv2.MORPH_OPEN, kernel)
    if stage_name == "closing":
        return cv2.morphologyEx(otsu_bin, cv2.MORPH_CLOSE, kernel)
    return gray


def load_member2_outputs(m2_df, m2_results_dir, image_name, image_stem, split_name):
    m2_feats = {
        "edge_density": 0.0,
        "mean_edge_strength": 0.0,
        "orientation_ratio": 0.0,
    }
    if m2_df is not None and not m2_df.empty:
        df = m2_df
        if "split" in df.columns and (df["split"].astype(str) == split_name).any():
            df = df[df["split"].astype(str) == split_name].copy()

        if not df.empty:
            row = None
            if "image_name" in df.columns:
                names_series = df["image_name"].astype(str).str.strip()
                exact = df[names_series == image_name]
                if not exact.empty:
                    row = exact.iloc[0]
                else:
                    stem_match = df[names_series.apply(lambda s: Path(s).stem == image_stem)]
                    if not stem_match.empty:
                        row = stem_match.iloc[0]

            if row is not None:
                for col in ["edge_density", "mean_edge_strength", "orientation_ratio"]:
                    if col in row and pd.notna(row[col]):
                        m2_feats[col] = float(row[col])
            else:
                print(f"Warning: '{image_name}' ({split_name}) not found in Member 2 CSV; using 0.0 for M2 features.")

    stage_names = ["canny", "sobel", "otsu", "opening", "closing"]
    stages = {
        name: _find_stage_image(m2_results_dir, name, image_stem, split_name=split_name)
        for name in stage_names
    }

    return stages, m2_feats


def chain_code_8dirs(contour):
    # Compute normalized 8-direction Freeman chain code histogram along boundary contour
    pts = contour.reshape(-1, 2)
    hist = np.zeros(8, dtype=np.float64)
    if len(pts) < 2:
        return hist

    dir_map = {
        (1, 0): 0,
        (1, -1): 1,
        (0, -1): 2,
        (-1, -1): 3,
        (-1, 0): 4,
        (-1, 1): 5,
        (0, 1): 6,
        (1, 1): 7,
    }

    for idx in range(len(pts)):
        x1, y1 = pts[idx]
        x2, y2 = pts[(idx + 1) % len(pts)]
        dx = int(np.clip(x2 - x1, -1, 1))
        dy = int(np.clip(y2 - y1, -1, 1))
        if dx == 0 and dy == 0:
            continue
        code = dir_map.get((dx, dy), 0)
        hist[code] += 1.0

    total = hist.sum()
    if total > 0:
        hist /= total
    return hist


def extract_shape_12(mask_img, fallback_gray):
    # Extract 8 chain code features and 4 geometric shape features
    if mask_img is not None:
        mask = mask_img if len(mask_img.shape) == 2 else cv2.cvtColor(mask_img, cv2.COLOR_BGR2GRAY)
        # Ensure binary thresholding even if an incoming mask is grayscale
        _, binary = cv2.threshold(mask, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = binary.astype(np.uint8)
    else:
        _, binary = cv2.threshold(fallback_gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        binary = binary.astype(np.uint8)

    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        feats = {f"chain_dir_{i}": 0.0 for i in range(8)}
        feats.update({
            "shape_area": 0.0,
            "shape_perimeter": 0.0,
            "shape_circularity": 0.0,
            "shape_aspect_ratio": 0.0,
        })
        return feats

    cnt = max(contours, key=cv2.contourArea)
    cc_hist = chain_code_8dirs(cnt)
    area = float(cv2.contourArea(cnt))
    perimeter = float(cv2.arcLength(cnt, True))
    _, _, w, h = cv2.boundingRect(cnt)
    circularity = float((4.0 * np.pi * area) / (perimeter**2 + 1e-8))
    aspect_ratio = float(w) / (float(h) + 1e-8)

    feats = {f"chain_dir_{i}": float(cc_hist[i]) for i in range(8)}
    feats.update({
        "shape_area": area,
        "shape_perimeter": perimeter,
        "shape_circularity": circularity,
        "shape_aspect_ratio": aspect_ratio,
    })
    return feats


def glcm_4metrics(gray_img, dx, dy, levels=8):
    # Quantize intensity into 8 gray levels and compute GLCM descriptors
    q = np.floor((gray_img.astype(np.float32) / 256.0) * levels).astype(np.int32)
    q = np.clip(q, 0, levels - 1)

    h, w = q.shape
    x_start = max(0, -dx)
    x_end = min(w, w - dx)
    y_start = max(0, -dy)
    y_end = min(h, h - dy)

    i_vals = q[y_start:y_end, x_start:x_end]
    j_vals = q[y_start + dy : y_end + dy, x_start + dx : x_end + dx]

    glcm = np.zeros((levels, levels), dtype=np.float64)
    np.add.at(glcm, (i_vals, j_vals), 1.0)
    total = glcm.sum()
    if total > 0:
        glcm /= total

    idx_i, idx_j = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    contrast = float(np.sum(((idx_i - idx_j) ** 2) * glcm))
    homogeneity = float(np.sum(glcm / (1.0 + (idx_i - idx_j) ** 2)))
    energy = float(np.sum(glcm**2))
    entropy = float(-np.sum(glcm * np.log2(glcm + 1e-12)))
    return contrast, homogeneity, energy, entropy


def extract_texture_16(gray_img):
    # Compute contrast, homogeneity, energy, and entropy across 4 directions
    directions = [(1, 0), (1, -1), (0, -1), (-1, -1)]
    angles = ["0deg", "45deg", "90deg", "135deg"]
    feats = {}
    for ang, (dx, dy) in zip(angles, directions):
        c, h, eng, ent = glcm_4metrics(gray_img, dx, dy, levels=8)
        feats[f"contrast_{ang}"] = c
        feats[f"homogeneity_{ang}"] = h
        feats[f"energy_{ang}"] = eng
        feats[f"entropy_{ang}"] = ent
    return feats


def save_seven_images(original, enhanced, stages, gray, split_name, stem_name):
    # Save 7 images for each processed sample separated by split
    sample_dir = IMAGES_DIR / split_name / stem_name
    sample_dir.mkdir(parents=True, exist_ok=True)

    canny = stages.get("canny") if stages.get("canny") is not None else _compute_fallback_stage("canny", gray)
    sobel = stages.get("sobel") if stages.get("sobel") is not None else _compute_fallback_stage("sobel", gray)
    otsu = stages.get("otsu") if stages.get("otsu") is not None else _compute_fallback_stage("otsu", gray)
    opening = stages.get("opening") if stages.get("opening") is not None else _compute_fallback_stage("opening", gray)
    closing = stages.get("closing") if stages.get("closing") is not None else _compute_fallback_stage("closing", gray)

    cv2.imwrite(str(sample_dir / "img1_original.png"), original)
    cv2.imwrite(str(sample_dir / "img2_enhanced.png"), enhanced)
    cv2.imwrite(str(sample_dir / "img3_canny.png"), canny)
    cv2.imwrite(str(sample_dir / "img4_sobel.png"), sobel)
    cv2.imwrite(str(sample_dir / "img5_otsu.png"), otsu)
    cv2.imwrite(str(sample_dir / "img6_opening.png"), opening)
    cv2.imwrite(str(sample_dir / "img7_closing.png"), closing)


def run_member3():
    m2_df = _load_member2_dataframe(MEMBER2_RESULTS_DIR)
    final_rows = []
    last_shape_12 = {}
    last_texture_16 = {}

    for split_name in SPLITS_TO_PROCESS:
        split_dir = DATASET_ROOT / split_name
        if not split_dir.exists():
            print(f"Warning: split folder not found, skipping: {split_dir}")
            continue

        image_paths = [
            p for p in sorted(split_dir.rglob("*"))
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ]
        if not image_paths:
            print(f"Warning: no images found in: {split_dir}")
            continue

        for img_path in image_paths:
            original = cv2.imread(str(img_path))
            if original is None:
                continue

            # Receive enhanced image and 15 features from Member 1 output
            enhanced, m1_vec = process_image(str(img_path))
            gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)

            # Receive Member 2 stage images and 3 edge features
            stages, m2_feats = load_member2_outputs(
                m2_df=m2_df,
                m2_results_dir=MEMBER2_RESULTS_DIR,
                image_name=img_path.name,
                image_stem=img_path.stem,
                split_name=split_name,
            )

            # Compute 28 Member 3 features (12 shape + 16 GLCM)
            closing_mask = stages.get("closing")
            if closing_mask is None:
                closing_mask = _compute_fallback_stage("closing", gray)
            shape_12 = extract_shape_12(closing_mask, gray)
            texture_16 = extract_texture_16(gray)
            last_shape_12 = shape_12
            last_texture_16 = texture_16

            rel_parts = img_path.relative_to(split_dir).parts
            label = rel_parts[0] if len(rel_parts) > 1 else "unlabeled"

            row = {
                "filename": img_path.name,
                "split": split_name,
                "label": label,
            }
            for name, val in zip(M1_FEATURE_NAMES, m1_vec):
                row[name] = float(val)
            row.update(m2_feats)
            row.update(shape_12)
            row.update(texture_16)

            final_rows.append(row)

            save_seven_images(
                original=cv2.resize(original, (224, 224)),
                enhanced=enhanced,
                stages=stages,
                gray=gray,
                split_name=split_name,
                stem_name=img_path.stem,
            )

    if not final_rows:
        raise FileNotFoundError(f"No images found in splits {SPLITS_TO_PROCESS} under: {DATASET_ROOT}")

    # Export combined CSV with all 46 features
    final_df = pd.DataFrame(final_rows)
    metadata = [col for col in ["filename", "split", "label"] if col in final_df.columns]
    feature_columns = [col for col in final_df.columns if col not in metadata]
    final_df = final_df[metadata + feature_columns]

    final_csv_path = OUTPUT_DIR / "final_features_46.csv"
    final_df.to_csv(final_csv_path, index=False, encoding="utf-8-sig")

    print("Processed images:", len(final_df))
    print("Splits processed:", SPLITS_TO_PROCESS)
    print("Member 1 features:", len(M1_FEATURE_NAMES))
    print("Member 2 features:", 3)
    print("Member 3 features:", len(last_shape_12) + len(last_texture_16))
    print("Total features:", len(feature_columns))
    print("CSV saved at:", final_csv_path)
    print("Seven images saved at:", IMAGES_DIR)


if __name__ == "__main__":
    run_member3()
