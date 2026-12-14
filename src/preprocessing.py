"""Segmentasi objek buah dengan Otsu dan fallback HSV."""
import cv2
import numpy as np


def segment_fruit(image: np.ndarray):
    """Kembalikan citra RGB, mask biner, dan citra hasil segmentasi."""
    if image is None or image.size == 0:
        raise ValueError("Citra kosong.")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if np.mean(mask > 0) > 0.85:
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array([0, 35, 20]), np.array([179, 255, 255]))
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        raise ValueError("Segmentasi gagal: objek buah tidak ditemukan.")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = np.where(labels == largest, 255, 0).astype(np.uint8)
    segmented = cv2.bitwise_and(image, image, mask=mask)
    return image, mask, segmented
