"""
member1_color_prep.py  (Member 1: preprocessing + color features)

Input : raw burn image (BGR, read with cv2.imread)
Output: enhanced BGR image (for Member 2) + 15 features (12 color + 3 illumination)

Usage:
    python member1_color_prep.py demo   -> builds one comparison image (stages side by side)
    python member1_color_prep.py all    -> processes the whole dataset, saves images + CSV

NOTE: features are computed on the WHOLE image (no skin/burn mask).
"""

import os
import sys
import csv
import cv2
import numpy as np
from tqdm import tqdm

# ====================== Paths (change if needed) ======================
DATASET_ROOT = r"D:\CV\archive\skin burn dataset"
OUT_ROOT = r"D:\CV\Result"
ENHANCED_DIR = os.path.join(OUT_ROOT, "enhanced")
CSV_PATH = os.path.join(OUT_ROOT, "features_member1.csv")
DEMO_IMAGE = os.path.join(DATASET_ROOT, "train", "1st degree burn", "0_img13.jpg")
DEMO_OUT = os.path.join(OUT_ROOT, "comparison_demo.png")

SPLITS = ["train", "valid", "test"]
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
IMG_SIZE = (224, 224)

FEATURE_NAMES = [
    "H_mean", "H_std", "S_mean", "S_std", "V_mean", "V_std",
    "a_mean", "a_std", "b_mean", "b_std",
    "R_mean", "G_mean",
    "L_mean", "L_std", "L_range",
]


# ====================== Core pipeline ======================
def preprocess(img_bgr):
    """Resize -> denoise -> color spaces -> CLAHE. Returns all stages."""
    img = cv2.resize(img_bgr, IMG_SIZE)

    # Noise removal: Gaussian then Median
    gauss = cv2.GaussianBlur(img, (5, 5), 0)
    denoised = cv2.medianBlur(gauss, 5)

    # Color spaces
    hsv = cv2.cvtColor(denoised, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)

    # CLAHE on the L channel only
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab_enh = cv2.merge([clahe.apply(l), a, b])
    enhanced = cv2.cvtColor(lab_enh, cv2.COLOR_LAB2BGR)

    return img, denoised, hsv, lab, enhanced


def extract_features(enhanced):
    """15 features: 12 color + 3 illumination, computed on the enhanced image."""
    hsv = cv2.cvtColor(enhanced, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
    B, G, R = cv2.split(enhanced)
    H, S, V = cv2.split(hsv)
    L, A, Bb = cv2.split(lab)

    feats = []
    for ch in (H, S, V, A, Bb):              # 10 color features
        feats += [ch.mean(), ch.std()]
    feats += [R.mean(), G.mean()]            # 12 color features total
    feats += [L.mean(), L.std(), float(L.max()) - float(L.min())]  # 15 total
    return np.array(feats, dtype=np.float32)


def process_image(path):
    """Main function for the team: path -> (enhanced_bgr, features_15)."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    _, _, _, _, enhanced = preprocess(img)
    return enhanced, extract_features(enhanced)


# ====================== Step 1: comparison image ======================
def labeled_panel(image, title):
    """Add a title bar on top of an image."""
    bar = np.zeros((30, image.shape[1], 3), dtype=np.uint8)
    cv2.putText(bar, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, image])


def make_comparison(path, out_path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    original, denoised, hsv, lab, enhanced = preprocess(img)
    panels = [
        labeled_panel(original, "1. Original"),
        labeled_panel(denoised, "2. Denoised"),
        labeled_panel(hsv, "3. HSV"),
        labeled_panel(lab, "4. Lab"),
        labeled_panel(enhanced, "5. CLAHE"),
    ]
    cv2.imwrite(out_path, cv2.hconcat(panels))
    print("Saved comparison image:", out_path)


# ====================== Steps 2+3: whole dataset ======================
def collect_images(splits):
    """Walk split/class folders. Class names are read from the folders themselves.
    Images placed directly inside a split folder (e.g. test) get label 'unlabeled'."""
    items = []
    for split in splits:
        split_dir = os.path.join(DATASET_ROOT, split)
        if not os.path.isdir(split_dir):
            print("Missing split folder, skipping:", split_dir)
            continue
        for entry in sorted(os.listdir(split_dir)):
            entry_path = os.path.join(split_dir, entry)
            if os.path.isdir(entry_path):
                # class folder
                for name in sorted(os.listdir(entry_path)):
                    if name.lower().endswith(IMG_EXTS):
                        items.append((split, entry, name, os.path.join(entry_path, name)))
            elif entry.lower().endswith(IMG_EXTS):
                # flat image directly inside the split folder
                items.append((split, "unlabeled", entry, entry_path))
    return items


def run_dataset(splits, append=False):
    items = collect_images(splits)
    print(f"Found {len(items)} images")
    os.makedirs(OUT_ROOT, exist_ok=True)

    bad = 0
    with open(CSV_PATH, "a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not append:
            writer.writerow(["split", "label", "filename"] + FEATURE_NAMES)

        for split, label, name, path in tqdm(items):
            try:
                enhanced, feats = process_image(path)
            except FileNotFoundError:
                bad += 1
                continue

            out_dir = os.path.join(ENHANCED_DIR, split, label)
            os.makedirs(out_dir, exist_ok=True)
            out_name = os.path.splitext(name)[0] + ".png"
            cv2.imwrite(os.path.join(out_dir, out_name), enhanced)

            writer.writerow([split, label, out_name] + [round(float(v), 4) for v in feats])

    print(f"Done. Unreadable images skipped: {bad}")
    print("Enhanced images:", ENHANCED_DIR)
    print("Features CSV   :", CSV_PATH)


# ====================== Entry point ======================
if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if mode == "demo":
        make_comparison(DEMO_IMAGE, DEMO_OUT)
    elif mode == "all":
        run_dataset(SPLITS)
    elif mode == "test":
        # Only the test split, appended to the existing CSV (run AFTER 'all')
        run_dataset(["test"], append=True)
    else:
        print("Usage: python member1_color_prep.py [demo|all|test]")
        