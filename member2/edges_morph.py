
import sys
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# مسارات المشروع
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MEMBER1_DIR = PROJECT_ROOT / "member1"
DATASET_DIR = MEMBER1_DIR / "dataset" / "sample" / "train"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# استيراد كود Member 1
sys.path.insert(0, str(MEMBER1_DIR))
from member1_color_prep import process_image

# البحث عن الصور
extensions = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
image_files = []

for ext in extensions:
    image_files.extend(DATASET_DIR.rglob(ext))

image_files = sorted(image_files)

if not image_files:
    raise FileNotFoundError(
        f"No images found in: {DATASET_DIR}"
    )

# اختيار أول صورة للتجربة
image_path = image_files[0]
print("Image used for testing:", image_path.name)

# Preprocessing من Member 1
enhanced_image, color_features = process_image(str(image_path))

# تحويل إلى Grayscale
gray = cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2GRAY)

# 1) Canny Edge Detection
canny = cv2.Canny(gray, 100, 200)

# 2) Sobel Edge Detection
sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

sobel_magnitude = np.sqrt(sobel_x**2 + sobel_y**2)
sobel = cv2.normalize(
    sobel_magnitude, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

# 3) Otsu Thresholding
_, otsu = cv2.threshold(
    gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
)

# 4) Morphological Opening
kernel = np.ones((3, 3), np.uint8)

opening = cv2.morphologyEx(
    otsu, cv2.MORPH_OPEN, kernel, iterations=1
)

# 5) Morphological Closing
closing = cv2.morphologyEx(
    opening, cv2.MORPH_CLOSE, kernel, iterations=1
)

# 6) استخراج 3 خصائص من الحواف

# كثافة الحواف: نسبة بكسلات الحواف إلى كل الصورة
edge_density = np.count_nonzero(canny) / canny.size

# متوسط قوة الحواف
mean_edge_strength = float(np.mean(sobel_magnitude))

# توازن الاتجاهات: متوسط التدرج الأفقي مقارنة بالرأسي
mean_gx = float(np.mean(np.abs(sobel_x)))
mean_gy = float(np.mean(np.abs(sobel_y)))

orientation_ratio = mean_gx / (mean_gy + 1e-8)

# تجهيز صف الخصائص
features_row = {
    "image_name": image_path.name,
    "edge_density": edge_density,
    "mean_edge_strength": mean_edge_strength,
    "orientation_ratio": orientation_ratio
}

# حفظ الصور
cv2.imwrite(str(RESULTS_DIR / "enhanced.png"), enhanced_image)
cv2.imwrite(str(RESULTS_DIR / "canny.png"), canny)
cv2.imwrite(str(RESULTS_DIR / "sobel.png"), sobel)
cv2.imwrite(str(RESULTS_DIR / "otsu.png"), otsu)
cv2.imwrite(str(RESULTS_DIR / "opening.png"), opening)
cv2.imwrite(str(RESULTS_DIR / "closing.png"), closing)

# حفظ الخصائص في CSV
features_df = pd.DataFrame([features_row])
features_df.to_csv(
    RESULTS_DIR / "edges_morph_features.csv",
    index=False
)

# عرض النتائج
images = [
    ("Enhanced Image", cv2.cvtColor(enhanced_image, cv2.COLOR_BGR2RGB)),
    ("Canny", canny),
    ("Sobel", sobel),
    ("Otsu", otsu),
    ("Opening", opening),
    ("Closing", closing)
]

plt.figure(figsize=(12, 8))

for i, (title, image) in enumerate(images, 1):
    plt.subplot(2, 3, i)
    if len(image.shape) == 2:
        plt.imshow(image, cmap="gray")
    else:
        plt.imshow(image)
    plt.title(title)
    plt.axis("off")

plt.tight_layout()
plt.show()

print("\n done .")
print("number of images:", len(image_files))
print("Extracted features:")
print(features_df)
print("\nLocation to save results:", RESULTS_DIR)
