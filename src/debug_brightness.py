#!/usr/bin/env python3
"""
Debug brightness and color values for all tiles in a snippet.
"""
import cv2
import json
import sys

# Load ground truth (stored by column)
with open('ground_truth_annotations.json') as f:
    gt_data = json.load(f)['tile_00000.jpeg']['data']

# Convert to row-major format (6 rows x 8 cols)
ground_truth = [[] for _ in range(6)]
for col_entry in gt_data:
    col_idx = col_entry['col']
    tiles = col_entry['tiles']
    for row_idx, label in enumerate(tiles):
        ground_truth[row_idx].append(label)

# Load image
img_path = 'luna_map/Luna Scroll Viewer_files/tile_00000.jpeg'
gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
bgr_img = cv2.imread(img_path)

img_height, img_width = gray_img.shape
tile_height = img_height // 6
approx_cols = max(1, round(img_width / tile_height))
tile_width = img_width // approx_cols

print("Brightness analysis for ground truth tiles:")
print("=" * 120)
print(f"{'Row':<4} {'Col':<4} {'Label':<6} {'Brightness':<12} {'G-R Diff':<12} {'B Avg':<10} {'G Avg':<10} {'R Avg':<10}")
print("-" * 120)

for row_idx, row in enumerate(ground_truth):
    for col_idx, label in enumerate(row):
        # Extract tile
        r1 = row_idx * tile_height
        r2 = r1 + tile_height
        c1 = col_idx * tile_width
        c2 = c1 + tile_width
        
        gray_tile = gray_img[r1:r2, c1:c2]
        bgr_tile = bgr_img[r1:r2, c1:c2]
        
        brightness = gray_tile.mean()
        
        b_avg = bgr_tile[:,:,0].mean()
        g_avg = bgr_tile[:,:,1].mean()
        r_avg = bgr_tile[:,:,2].mean()
        g_r_diff = g_avg - r_avg
        
        label_str = str(label)
        print(f"{row_idx:<4} {col_idx:<4} {label_str:<6} {brightness:<12.1f} {g_r_diff:<12.1f} {b_avg:<10.1f} {g_avg:<10.1f} {r_avg:<10.1f}")

print("\n\nSummary by label:")
print("=" * 80)

summary = {}
for row_idx, row in enumerate(ground_truth):
    for col_idx, label in enumerate(row):
        r1 = row_idx * tile_height
        r2 = r1 + tile_height
        c1 = col_idx * tile_width
        c2 = c1 + tile_width
        
        gray_tile = gray_img[r1:r2, c1:c2]
        brightness = gray_tile.mean()
        
        bgr_tile = bgr_img[r1:r2, c1:c2]
        g_r_diff = bgr_tile[:,:,1].mean() - bgr_tile[:,:,2].mean()
        
        label_str = str(label)
        if label_str not in summary:
            summary[label_str] = []
        summary[label_str].append({'brightness': brightness, 'g_r_diff': g_r_diff})

for label in ['0', '1', '2', 'C']:
    if label in summary:
        data = summary[label]
        brightnesses = [d['brightness'] for d in data]
        g_r_diffs = [d['g_r_diff'] for d in data]
        
        print(f"\nLabel {label} ({len(data)} tiles):")
        print(f"  Brightness: min={min(brightnesses):.1f}, max={max(brightnesses):.1f}, mean={sum(brightnesses)/len(brightnesses):.1f}")
        print(f"  G-R Diff:   min={min(g_r_diffs):.1f}, max={max(g_r_diffs):.1f}, mean={sum(g_r_diffs)/len(g_r_diffs):.1f}")
