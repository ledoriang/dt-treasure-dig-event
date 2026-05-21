#!/usr/bin/env python3
"""Check tile brightness ranges to calibrate heuristics."""

import cv2
import os

def _to_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Unable to read: {path}")
    return img

snippet_path = "luna_map/Luna Scroll Viewer_files/tile_00001.jpeg"
gray_img = _to_gray(snippet_path)
img_height, img_width = gray_img.shape

ROWS = 6
tile_height = img_height // ROWS
approx_cols = max(1, round(img_width / tile_height))
tile_width = img_width // approx_cols

print(f"tile_00001: {img_width}x{img_height} -> {tile_width}x{tile_height} per tile, {approx_cols} cols")
print("\nTile brightness analysis (what user expects vs. actual):")
print("Row | Col | Expected | Mean | Range | Min-Max")
print("-" * 60)

expected = {
    (0, 0): 1, (1, 0): 1, (2, 0): 1, (3, 0): 1, (4, 0): 2, (5, 0): "C",
    (0, 1): 1, (1, 1): 1, (2, 1): 1, (3, 1): 2, (4, 1): 0, (5, 1): 1,
    (0, 2): 1, (1, 2): 1, (2, 2): 2, (3, 2): 0, (4, 2): 1, (5, 2): 1,
}

for r in range(ROWS):
    for c in range(approx_cols):
        y1, y2 = r * tile_height, (r + 1) * tile_height
        x1, x2 = c * tile_width, (c + 1) * tile_width
        tile_crop = gray_img[y1:y2, x1:x2]
        
        exp = expected.get((r, c), "?")
        mean_b = tile_crop.mean()
        range_b = tile_crop.max() - tile_crop.min()
        min_max = f"{tile_crop.min()}-{tile_crop.max()}"
        
        print(f"{r} | {c} | {str(exp):8s} | {mean_b:6.1f} | {range_b:6.1f} | {min_max}")
