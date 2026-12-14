"""Ekstraksi fitur warna, tekstur, dan bentuk."""
import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from .preprocessing import segment_fruit


def extract_features(image: np.ndarray) -> np.ndarray:
    """Ekstrak fitur HSV, GLCM, dan eccentricity."""
    _, mask, segmented = segment_fruit(image)
    pixels = segmented[mask > 0]
    hsv = cv2.cvtColor(segmented, cv2.COLOR_RGB2HSV)[mask > 0]
    color = np.concatenate([pixels.mean(0), pixels.std(0), hsv.mean(0), hsv.std(0)])
    gray = cv2.cvtColor(segmented, cv2.COLOR_RGB2GRAY)
    quantized = (gray // 32).astype(np.uint8)
    glcm = graycomatrix(quantized, [1], [0], levels=8, symmetric=True, normed=True)
    texture = np.array([graycoprops(glcm, prop)[0, 0] for prop in
                        ("contrast", "dissimilarity", "homogeneity", "energy", "correlation")])
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    eccentricity = 0.0
    if contours:
        contour = max(contours, key=cv2.contourArea)
        if len(contour) >= 5:
            (_, _), (major, minor), _ = cv2.fitEllipse(contour)
            eccentricity = float(np.sqrt(max(0.0, 1 - (minor / max(major, 1e-6)) ** 2)))
    return np.r_[color, texture, eccentricity]


def extract_dataset_features(images):
    """Ekstrak semua fitur; gagal satu citra tidak menghentikan proses."""
    features, valid = [], []
    for index, image in enumerate(images):
        try:
            features.append(extract_features(image))
            valid.append(index)
        except (ValueError, cv2.error):
            continue
    if not features:
        raise ValueError("Semua citra gagal diproses atau segmentasi.")
    return np.asarray(features), np.asarray(valid)
