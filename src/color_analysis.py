"""Analyze color confusion matrix to understand grass vs clear misclassification."""

import json
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict

import sys
sys.path.insert(0, str(Path(__file__).parent))

from color_classifier_test import extract_tile_color_stats, compute_template_color_profiles
from ground_truth_utils import normalize_matrix


def analyze_tile_colors(image_path, gt_matrix, snippet_name):
    """Extract and analyze actual tile colors from a snippet."""
    ROWS = 6
    
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        return None
    
    img_height, img_width = img_bgr.shape[:2]
    tile_height = img_height // ROWS
    approx_cols = max(1, round(img_width / tile_height))
    tile_width = img_width // approx_cols
    
    expected = normalize_matrix(gt_matrix, mode="base")
    cols = len(expected[0])
    
    tile_colors_by_class = defaultdict(list)
    
    for r in range(ROWS):
        for c in range(cols):
            y1, y2 = r * tile_height, (r + 1) * tile_height
            x1, x2 = c * tile_width, (c + 1) * tile_width
            tile_bgr = img_bgr[y1:y2, x1:x2]
            
            label = expected[r][c]
            stats = extract_tile_color_stats(tile_bgr)
            tile_colors_by_class[label].append(stats)
    
    return tile_colors_by_class


def main():
    repo_root = Path(__file__).resolve().parents[1]
    template_dir = repo_root / "luna_map" / "tile_templates"
    images_dir = repo_root / "luna_map" / "Luna Scroll Viewer_files"
    gt_path = repo_root / "ground_truth_annotations.json"
    
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    
    profiles = compute_template_color_profiles(template_dir)
    
    print("Template Color Profiles:")
    print("="*80)
    for label in [0, 1, 2, "C"]:
        prof = profiles[label]
        if prof:
            print(f"Label {label}: RGB=({prof['r_mean']:6.1f}, {prof['g_mean']:6.1f}, {prof['b_mean']:6.1f})")
    
    print("\n" + "="*80)
    print("Actual Tile Colors from Snippets (Mean ± Std):")
    print("="*80)
    
    all_tiles_by_class = defaultdict(list)
    
    for snippet_name in sorted(gt.keys()):
        if not (isinstance(snippet_name, str) and snippet_name.endswith(".jpeg")):
            continue
        
        image_path = images_dir / snippet_name
        if not image_path.exists():
            continue
        
        try:
            gt_matrix = gt[snippet_name]["matrix_view"]["rows"]
            tile_colors = analyze_tile_colors(str(image_path), gt_matrix, snippet_name)
            
            if tile_colors:
                for label, stats_list in tile_colors.items():
                    all_tiles_by_class[label].extend(stats_list)
        
        except Exception as e:
            print(f"  Error processing {snippet_name}: {e}")
    
    for label in sorted([k for k in all_tiles_by_class.keys()], key=lambda x: (isinstance(x, str), x)):
        stats_list = all_tiles_by_class[label]
        if not stats_list:
            continue
        
        r_vals = [s['r_mean'] for s in stats_list]
        g_vals = [s['g_mean'] for s in stats_list]
        b_vals = [s['b_mean'] for s in stats_list]
        
        print(f"\nLabel {label} ({len(stats_list)} tiles):")
        print(f"  R: {np.mean(r_vals):6.1f} ± {np.std(r_vals):5.1f}  (range {min(r_vals):6.1f}–{max(r_vals):6.1f})")
        print(f"  G: {np.mean(g_vals):6.1f} ± {np.std(g_vals):5.1f}  (range {min(g_vals):6.1f}–{max(g_vals):6.1f})")
        print(f"  B: {np.mean(b_vals):6.1f} ± {np.std(b_vals):5.1f}  (range {min(b_vals):6.1f}–{max(b_vals):6.1f})")
        
        brightness = [s['brightness'] for s in stats_list]
        g_r_diff = [s['g_r_diff'] for s in stats_list]
        print(f"  Brightness: {np.mean(brightness):6.1f} ± {np.std(brightness):5.1f}")
        print(f"  G-R diff: {np.mean(g_r_diff):6.1f} ± {np.std(g_r_diff):5.1f}")
    
    print("\n" + "="*80)
    print("Key Observation: Grass (1) vs Clear (0) Overlap")
    print("="*80)
    if 0 in all_tiles_by_class and 1 in all_tiles_by_class:
        clear_r = [s['r_mean'] for s in all_tiles_by_class[0]]
        grass_r = [s['r_mean'] for s in all_tiles_by_class[1]]
        print(f"Clear R range:  {min(clear_r):.0f}–{max(clear_r):.0f}")
        print(f"Grass R range:  {min(grass_r):.0f}–{max(grass_r):.0f}")
        print(f"Overlap: {max(min(clear_r), min(grass_r)):.0f}–{min(max(clear_r), max(grass_r)):.0f}")


if __name__ == "__main__":
    main()
