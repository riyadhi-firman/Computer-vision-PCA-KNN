"""Pemuat dataset citra buah."""
from pathlib import Path
import cv2
import numpy as np

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_dataset(root: str, image_size=(128, 128)):
    """Muat citra dan label dari folder kelas."""
    path = Path(root)
    if not path.exists():
        raise FileNotFoundError(f"Folder dataset tidak ditemukan: {path}")
    images, labels, files = [], [], []
    for class_dir in sorted(p for p in path.iterdir() if p.is_dir()):
        for file in sorted(class_dir.rglob("*")):
            if file.suffix.lower() not in EXTENSIONS:
                continue
            image = cv2.imread(str(file))
            if image is None:
                continue
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = cv2.resize(image, image_size, interpolation=cv2.INTER_AREA)
            images.append(image)
            labels.append(class_dir.name)
            files.append(str(file))
    if not images:
        raise ValueError("Dataset kosong atau tidak berisi file gambar valid.")
    return np.asarray(images), np.asarray(labels), files
