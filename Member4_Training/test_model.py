import importlib.util
import random
import sys
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
import pandas as pd
from train_models import engineer_features

BASE_DIR = Path(__file__).resolve().parent

# Load dip_engine-v2.py dynamically to extract the 46 base DIP features
spec = importlib.util.spec_from_file_location("dip_engine_v2", BASE_DIR / "dip_engine-v2.py")
dip_engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dip_engine)

# Load trained model bundle (ExtraTrees + 107 Engineered Features)
bundle = joblib.load(BASE_DIR / "burn_model_bundle.joblib")
pipeline = bundle["pipeline"]
class_names = bundle["class_names"]
base_cols = bundle["base_feature_cols"]
feature_cols = bundle["feature_cols"]

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def make_labeled_tile(img, title, size=(224, 224)):
    if len(img.shape) == 2:
        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    bgr = cv2.resize(bgr, size)
    bar = np.zeros((32, size[0], 3), dtype=np.uint8)
    cv2.putText(bar, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack([bar, bgr])


def save_visual_summary(seven_images, pred_label, confidence, out_path):
    tiles = [
        make_labeled_tile(seven_images["original"], "1. Original"),
        make_labeled_tile(seven_images["enhanced"], "2. CLAHE Enhanced"),
        make_labeled_tile(seven_images["canny"], "3. Canny Edges"),
        make_labeled_tile(seven_images["sobel"], "4. Sobel Gradient"),
        make_labeled_tile(seven_images["otsu"], "5. Otsu Threshold"),
        make_labeled_tile(seven_images["opening"], "6. Morph Opening"),
        make_labeled_tile(seven_images["closing"], "7. Morph Closing"),
    ]

    # Result summary card as the 8th tile (2 rows x 4 columns)
    info_tile = np.zeros_like(tiles[0])
    cv2.putText(info_tile, "PREDICTION:", (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2, cv2.LINE_AA)
    cv2.putText(info_tile, pred_label, (15, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (0, 255, 120), 2, cv2.LINE_AA)
    cv2.putText(info_tile, f"Conf: {confidence:.2f}%", (15, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    tiles.append(info_tile)

    row1 = np.hstack(tiles[:4])
    row2 = np.hstack(tiles[4:])
    grid = np.vstack([row1, row2])
    cv2.imwrite(str(out_path), grid)


def predict_single(image_path, true_label=None, save_preview=True):
    t0 = time.perf_counter()

    # 1. Extract the 46 base features and 7 visual processing stages
    row_dict, seven_images = dip_engine.process_single_image_for_app(image_path)

    # 2. Apply the same Feature Engineering pipeline (46 -> 107 features)
    df_base = pd.DataFrame([{col: row_dict[col] for col in base_cols}])
    df_eng = engineer_features(df_base)
    X_input = np.nan_to_num(df_eng[feature_cols].values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    # 3. Predict burn degree probabilities
    probs = pipeline.predict_proba(X_input)[0]
    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]
    confidence = probs[pred_idx] * 100.0
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    print("\n==================================================")
    print(f"Image      : {Path(image_path).name}")
    if true_label:
        status = "CORRECT" if true_label == pred_label else "WRONG"
        print(f"True Label : {true_label}  [{status}]")
    print(f"Predicted  : {pred_label} ({confidence:.2f}%)")
    print(f"Time       : {elapsed_ms:.1f} ms")
    print("Probabilities:")
    for cname, p in zip(class_names, probs):
        bar = "#" * int(p * 30)
        print(f"  - {cname:<18}: {p * 100:6.2f}% | {bar}")

    if save_preview:
        out_img = BASE_DIR / "test_prediction_preview.png"
        save_visual_summary(seven_images, pred_label, confidence, out_img)
        print(f"Visual preview saved at: {out_img}")

    return pred_label == true_label if true_label else None


def main():
    print(f"Loaded Model: {bundle.get('best_model_name')} (Eval Acc: {bundle.get('best_accuracy', 0) * 100:.2f}%)")
    dataset_dir = BASE_DIR / "skin burn dataset"

    # Mode 1: Test a specific image passed via terminal argument
    if len(sys.argv) > 1 and sys.argv[1] != "--batch":
        img_path = Path(sys.argv[1])
        if not img_path.exists():
            print(f"File not found: {img_path}")
            return
        predict_single(img_path, save_preview=True)
        return

    # Mode 2: Quick batch test on 10 random labeled images from 'valid'
    if len(sys.argv) > 1 and sys.argv[1] == "--batch":
        valid_dir = dataset_dir / "valid"
        all_valid = [p for p in valid_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
        samples = random.sample(all_valid, min(10, len(all_valid)))
        correct = 0
        for p in samples:
            if predict_single(p, true_label=p.parent.name, save_preview=False):
                correct += 1
        print(f"\n>>> Batch Summary: {correct}/{len(samples)} correct ({correct / len(samples) * 100:.1f}%)")
        return

    # Mode 3 (Default): Pick 1 random unseen image from 'test' folder
    test_dir = dataset_dir / "test"
    test_images = [p for p in test_dir.glob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]
    if not test_images:
        print("No images found in test folder. Pass an image path manually.")
        return

    chosen = random.choice(test_images)
    predict_single(chosen, save_preview=True)


if __name__ == "__main__":
    main()