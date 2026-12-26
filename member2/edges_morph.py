import sys
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMBER1_DIR = PROJECT_ROOT / "member1"
DATASET_ROOT = Path(r"B:\BurnGuard-main\skin burn dataset")
RESULTS_DIR = Path(__file__).resolve().parent / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Import Member 1 preprocessing
sys.path.insert(0, str(MEMBER1_DIR))
from member1_color_prep import process_image

# Supported image formats
SUPPORTED_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".webp"
}

# Morphology kernel
kernel = np.ones((3, 3), np.uint8)


def extract_edge_features(image_path):

    # Member 1 preprocessing
    enhanced_image, color_features = process_image(str(image_path))

    # Convert to grayscale
    gray = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2GRAY)

    # 1. Canny
    canny = cv2.Canny(gray, 100, 200)

    # 2. Sobel
    sobel_x = cv2.Sobel(
        gray, cv2.CV_64F, 1, 0, ksize=3
    )
    sobel_y = cv2.Sobel(
        gray, cv2.CV_64F, 0, 1, ksize=3
    )

    sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)

    sobel = cv2.normalize(
        sobel_magnitude,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    ).astype(np.uint8)

    # 3. Otsu Thresholding
    _, otsu = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # 4. Morphological Opening
    opening = cv2.morphologyEx(
        otsu,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1
    )

    # 5. Morphological Closing
    closing = cv2.morphologyEx(
        opening,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    # 6. Extract features
    edge_density = np.count_nonzero(canny) / canny.size

    mean_edge_strength = float(
        np.mean(sobel_magnitude)
    )

    mean_gx = float(np.mean(np.abs(sobel_x)))
    mean_gy = float(np.mean(np.abs(sobel_y)))

    orientation_ratio = mean_gx / (mean_gy + 1e-8)

    features = {
        "edge_density": edge_density,
        "mean_edge_strength": mean_edge_strength,
        "orientation_ratio": orientation_ratio
    }

    processed_images = {
        "enhanced": enhanced_image,
        "canny": canny,
        "sobel": sobel,
        "otsu": otsu,
        "opening": opening,
        "closing": closing
    }

    return features, processed_images


def process_dataset(split_name):

    split_dir = DATASET_ROOT / split_name

    if not split_dir.exists():
        print(f"Folder not found: {split_dir}")
        return 0, 0

    # Find ALL images in all class folders
    image_files = sorted([
        p for p in split_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ])

    print(f"\nProcessing {split_name}: {len(image_files)} images")

    if not image_files:
        print("No images found!")
        return 0, 0

    rows = []
    failed_images = []
    preview_saved = False

    for index, image_path in enumerate(image_files, start=1):

        try:
            features, processed = extract_edge_features(image_path)

            # Class name is the parent folder name; flat images inside split get 'unlabeled'
            parts = image_path.relative_to(split_dir).parts
            label = parts[0] if len(parts) > 1 else "unlabeled"

            row = {
                "image_name": image_path.name,
                "relative_path": image_path.relative_to(DATASET_ROOT).as_posix(),
                "label": label,
                "split": split_name,
                **features
            }

            rows.append(row)

            # Save preview images for the first successful image only
            if not preview_saved:
                preview_dir = RESULTS_DIR / "previews" / split_name
                preview_dir.mkdir(parents=True, exist_ok=True)

                for name, image in processed.items():
                    cv2.imwrite(
                        str(preview_dir / f"{name}.png"),
                        image
                    )

                preview_saved = True

        except Exception as error:
            failed_images.append({
                "image_path": str(image_path),
                "error": str(error)
            })

        if index % 500 == 0 or index == len(image_files):
            print(f"Processed {index}/{len(image_files)}")

    # Save successful features
    output_csv = RESULTS_DIR / f"edges_morph_{split_name}.csv"

    pd.DataFrame(rows).to_csv(
        output_csv,
        index=False
    )

    # Save failed image report if needed
    if failed_images:
        failed_csv = RESULTS_DIR / f"failed_{split_name}.csv"

        pd.DataFrame(failed_images).to_csv(
            failed_csv,
            index=False
        )

    print(f"\n{split_name} results:")
    print(f"Successful: {len(rows)}")
    print(f"Failed: {len(failed_images)}")
    print(f"CSV saved at: {output_csv}")

    return len(rows), len(failed_images)


if __name__ == "__main__":

    total_success = 0
    total_failed = 0

    # Process train, validation, and test datasets
    for split in ["train", "valid", "test"]:
        success, failed = process_dataset(split)

        total_success += success
        total_failed += failed

    # Save combined results
    csv_files = [
        RESULTS_DIR / "edges_morph_train.csv",
        RESULTS_DIR / "edges_morph_valid.csv",
        RESULTS_DIR / "edges_morph_test.csv",
    ]

    available_dfs = [
        pd.read_csv(file)
        for file in csv_files
        if file.exists()
    ]

    if available_dfs:
        combined = pd.concat(
            available_dfs,
            ignore_index=True
        )

        combined.to_csv(
            RESULTS_DIR / "edges_morph_all.csv",
            index=False
        )

    print("\n========== FINAL REPORT ==========")
    print(f"Total successful images: {total_success}")
    print(f"Total failed images: {total_failed}")
    print(f"Total attempted images: {total_success + total_failed}")
    print("==================================")