#!/usr/bin/env python3
"""Analyze BGR color values for specific tiles to calibrate color detection."""

import cv2
import numpy as np

def _to_bgr(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Unable to read: {path}")
    return img

snippet_path = "luna_map/Luna Scroll Viewer_files/tile_00001.jpeg"
bgr_img = _to_bgr(snippet_path)
img_height, img_width = bgr_img.shape[:2]

ROWS = 6
tile_height = img_height // ROWS
approx_cols = max(1, round(img_width / tile_height))
tile_width = img_width // approx_cols

print(f"BGR Color Analysis for tile_00001:")
print("\nRow | Col | Expected | B_mean | G_mean | R_mean | B-G | B-R | R-G | Notes")
print("-" * 85)

expected = {
    (0, 0): 1, (1, 0): 1, (2, 0): 1, (3, 0): 1, (4, 0): 2, (5, 0): "C",
    (0, 1): 1, (1, 1): 1, (2, 1): 1, (3, 1): 2, (4, 1): 0, (5, 1): 1,
    (0, 2): 1, (1, 2): 1, (2, 2): 2, (3, 2): 0, (4, 2): 1, (5, 2): 1,
}

for r in range(ROWS):
    for c in range(approx_cols):
        y1, y2 = r * tile_height, (r + 1) * tile_height
        x1, x2 = c * tile_width, (c + 1) * tile_width
        tile_bgr = bgr_img[y1:y2, x1:x2]
        
        b_mean = tile_bgr[:,:,0].mean()
        g_mean = tile_bgr[:,:,1].mean()
        r_mean = tile_bgr[:,:,2].mean()
        
        exp = expected.get((r, c), "?")
        
        b_g = b_mean - g_mean
        b_r = b_mean - r_mean
        r_g = r_mean - g_mean
        
        notes = ""
        if b_r > 20 and b_g > 20:
            notes = "BLUE_STRONG"
        elif r_g > 25 and r_mean > 110:
            notes = "RED_STRONG"
        elif g_mean > 130 and r_mean < 120:
            notes = "GREEN_STRONG"
        
        print(f"{r} | {c} | {str(exp):8s} | {b_mean:6.1f} | {g_mean:6.1f} | {r_mean:6.1f} | {b_g:4.1f} | {b_r:4.1f} | {r_g:4.1f} | {notes}")
