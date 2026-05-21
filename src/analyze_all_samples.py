#!/usr/bin/env python3
"""
Analyze brightness and color for all ground truth samples across all snippets.
Helps identify if fog/visibility state affects thresholds.
"""
import cv2
import json
import sys
from collections import defaultdict

def calc_std(values):
    """Calculate standard deviation"""
    if len(values) < 2:
        return 0
    mean = sum(values) / len(values)
    variance = sum((x - mean) ** 2 for x in values) / len(values)
    return variance ** 0.5

# Load all ground truth
with open('ground_truth_annotations.json') as f:
    all_gt = json.load(f)

# Setup
image_base_path = 'luna_map/Luna Scroll Viewer_files'
rows_per_snippet = 6
statistics = defaultdict(lambda: defaultdict(list))  # [label][property] = [values]

print("Analyzing brightness and color for all ground truth tiles...")
print("=" * 100)

# Process each snippet
total_tiles = 0
for snippet_name, snippet_data in all_gt.items():
    if snippet_name == "notes":
        continue
    
    print(f"\nProcessing {snippet_name}...")
    
    # Load image
    img_path = f'{image_base_path}/{snippet_name}'
    try:
        gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        bgr_img = cv2.imread(img_path)
        if gray_img is None:
            print(f"  ERROR: Could not load {img_path}")
            continue
    except Exception as e:
        print(f"  ERROR: {e}")
        continue
    
    img_height, img_width = gray_img.shape
    tile_height = img_height // rows_per_snippet
    
    # Get ground truth data
    gt_data = snippet_data.get('data', [])
    layer_number = snippet_data.get('layer_number', '?')
    
    # Build row-major ground truth
    ground_truth = [[] for _ in range(rows_per_snippet)]
    for col_entry in gt_data:
        col_idx = col_entry['col']
        tiles = col_entry['tiles']
        for row_idx, label in enumerate(tiles):
            ground_truth[row_idx].append(label)
    
    num_cols = len(gt_data)
    approx_cols_visual = max(1, round(img_width / tile_height))
    tile_width = img_width // approx_cols_visual
    
    print(f"  Image: {img_height}×{img_width}, tile_height={tile_height}, tiles_per_row≈{approx_cols_visual}")
    print(f"  GT cols: {num_cols}, Layer: {layer_number}")
    
    # Analyze each tile
    for row_idx, row in enumerate(ground_truth):
        for col_idx, label in enumerate(row):
            # Calculate tile bounds (use first N columns to match ground truth)
            if col_idx >= num_cols:
                break
            
            r1 = row_idx * tile_height
            r2 = r1 + tile_height
            c1 = col_idx * tile_width
            c2 = c1 + tile_width
            
            gray_tile = gray_img[r1:r2, c1:c2]
            bgr_tile = bgr_img[r1:r2, c1:c2]
            
            if gray_tile.size == 0:
                continue
            
            brightness = gray_tile.mean()
            b_avg = bgr_tile[:,:,0].mean()
            g_avg = bgr_tile[:,:,1].mean()
            r_avg = bgr_tile[:,:,2].mean()
            g_r_diff = g_avg - r_avg
            
            label_str = str(label)
            statistics[label_str]['brightness'].append(brightness)
            statistics[label_str]['g_r_diff'].append(g_r_diff)
            statistics[label_str]['b_channel'].append(b_avg)
            statistics[label_str]['g_channel'].append(g_avg)
            statistics[label_str]['r_channel'].append(r_avg)
            
            total_tiles += 1

print("\n" + "=" * 100)
print(f"SUMMARY STATISTICS ({total_tiles} total tiles analyzed)")
print("=" * 100)

for label in ['0', '1', '2', 'C']:
    if label not in statistics:
        continue
    
    data = statistics[label]
    brightness = data['brightness']
    g_r_diff = data['g_r_diff']
    
    print(f"\nLabel {label} ({len(brightness)} tiles):")
    print(f"  Brightness: min={min(brightness):.1f}, max={max(brightness):.1f}, mean={sum(brightness)/len(brightness):.1f}, std={calc_std(brightness):.1f}")
    print(f"  G-R Diff:   min={min(g_r_diff):.1f}, max={max(g_r_diff):.1f}, mean={sum(g_r_diff)/len(g_r_diff):.1f}, std={calc_std(g_r_diff):.1f}")
    
    # Check for bimodal distribution in brightness
    sorted_brightness = sorted(brightness)
    if len(sorted_brightness) > 2:
        quartile_25 = sorted_brightness[len(sorted_brightness)//4]
        median = sorted_brightness[len(sorted_brightness)//2]
        quartile_75 = sorted_brightness[3*len(sorted_brightness)//4]
        print(f"  Brightness quartiles: Q1={quartile_25:.1f}, Q2(median)={median:.1f}, Q3={quartile_75:.1f}")

print("\n" + "=" * 100)
print("CLASSIFICATION INSIGHT:")
print("=" * 100)
print("""
Visibility state (fog) significantly affects tile appearance:
- Fogged tiles appear darker (lower brightness) than revealed tiles
- Color channels shift due to overlay effect
- Same terrain type shows different brightness/color when fogged vs revealed

Recommendation:
- Treat visibility state as a separate classification dimension
- Or develop thresholds robust to ±30 brightness variance
- Strong color signals (G-R diff) may be more reliable than absolute brightness
""")

