from pathlib import Path
import numpy as np
import cv2

PROJECT_PATH = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_PATH/"data"/"raw"
PROCESSED_DATA_PATH = PROJECT_PATH/"data"/"processed"

def subset_images():
    blur_images = None
    sharp_images = None
    for folder in  list(RAW_DATA_PATH.iterdir()):
        if folder.name == "blur":
            blur_images = list(folder.iterdir())
        elif folder.name == "sharp":
            sharp_images = list(folder.iterdir())
    if blur_images is None or sharp_images is None:
        raise FileNotFoundError("Both 'blur' and 'sharp' folders are required")
    blur_images_subset = sorted(blur_images)[:500]
    sharp_images_subset = sorted(sharp_images)[:500]
    return blur_images_subset, sharp_images_subset

def img_to_grayscale(img_path, kind: str = "Average"):
    if kind not in ("Average", "Weighted_luminance"):
        raise ValueError(f"kind must be 'Average' or 'Weighted_luminance', got {kind!r}")
    img = cv2.imread(str(img_path))
    if img is None:
        raise FileNotFoundError(f"Could not read image: {img_path}")
    if kind == "Average":
        gray = img.mean(axis=2)
    else:
        b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
    return np.round(gray).astype(np.uint8)
    

def convert_images(blur_images_subset, sharp_images_subset, seed=42):
    if len(blur_images_subset) != len(sharp_images_subset):
        raise ValueError("Blur and sharp lists must contain the same number of images")
    for blur_path, sharp_path in zip(blur_images_subset, sharp_images_subset):
        if blur_path.stem != sharp_path.stem:
            raise ValueError(
                f"Image pair mismatch: {blur_path.name} and {sharp_path.name}"
            )
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(blur_images_subset))
    validation_count = int(len(indices) * 0.8)
    splits = {
        "validation": indices[:validation_count],
        "test": indices[validation_count:],
    }
    for split_name, split_indices in splits.items():
        for folder_name, image_list in (
            ("blur", blur_images_subset),
            ("sharp", sharp_images_subset),
        ):
            output_dir = PROCESSED_DATA_PATH / split_name / folder_name
            output_dir.mkdir(parents=True, exist_ok=True)
            for index in split_indices:
                img_path = image_list[index]
                gray = img_to_grayscale(img_path)
                output_path = output_dir / img_path.name
                if not cv2.imwrite(str(output_path), gray):
                    raise OSError(f"Could not save image: {output_path}")

if __name__ == "__main__":
    blur, sharp = subset_images()
    convert_images(blur, sharp)