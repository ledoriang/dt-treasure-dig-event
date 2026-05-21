"""Debug specific failing snippets to understand the error."""

import cv2
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

from color_classifier_terrain import classify_terrain_tile, compute_terrain_profiles, extract_tile_color_stats
from ground_truth_utils import normalize_matrix


def debug_snippet(image_path, gt_matrix, profiles, snippet_name):
    """Detailed tile-by-tile debug of a single snippet."""
    ROWS = 6
    
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        print(f"Cannot read {image_path}")
        return
    
    img_height, img_width = img_bgr.shape[:2]
    tile_height = img_height // ROWS
    approx_cols = max(1, round(img_width / tile_height))
    tile_width = img_width // approx_cols
    
    expected = normalize_matrix(gt_matrix, mode="base")
    cols = len(expected[0])
    
    print(f"\n{'='*100}")
    print(f"DEBUG: {snippet_name}")
    print(f"Image: {img_height}×{img_width}, Tile ~{tile_height}×{tile_width}, Grid: {ROWS} rows × {approx_cols} cols")
    print(f"{'='*100}")
    print(f"{'R,C':<5} {'Exp':<5} {'Pred':<5} {'Match':<6} {'B':<7} {'G':<7} {'R':<7} {'G-R':<7}")
    print("-"*100)
    
    matches = 0
    total = 0
    
    for r in range(ROWS):
        for c in range(cols):
            y1, y2 = r * tile_height, (r + 1) * tile_height
            x1, x2 = c * tile_width, (c + 1) * tile_width
            tile_bgr = img_bgr[y1:y2, x1:x2]
            
            stats = extract_tile_color_stats(tile_bgr)
            label = classify_terrain_tile(tile_bgr, profiles)
            
            exp = expected[r][c]
            is_match = label == exp
            
            if is_match:
                matches += 1
            total += 1
            
            match_str = "✓" if is_match else "✗"
            print(f"[{r},{c}]  {exp:<5} {label:<5} {match_str:<6} {stats['b_mean']:6.0f} {stats['g_mean']:6.0f} {stats['r_mean']:6.0f} {stats['g_r_diff']:6.1f}")
    
    print("-"*100)
    accuracy = 100.0 * matches / total if total else 0
    print(f"Snippet accuracy: {matches}/{total} = {accuracy:.1f}%")


def main():
    repo_root = Path(__file__).resolve().parents[1]
    images_dir = repo_root / "luna_map" / "Luna Scroll Viewer_files"
    gt_path = repo_root / "ground_truth_annotations.json"
    
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    
    # Build terrain profiles
    print("Building terrain profiles from ground truth...")
    from color_classifier_terrain import compute_terrain_profiles
    profiles = compute_terrain_profiles(images_dir, gt)
    
    print("Profiles computed:")
    for label in [0, 1, 2]:
        if label in profiles:
            prof = profiles[label]
            print(f"  Label {label}: RGB=({prof['r_mean']:6.1f}, {prof['g_mean']:6.1f}, {prof['b_mean']:6.1f}), G-R={prof['g_r_diff']:6.1f}")
    
    # Debug struggling snippets
    for snippet_name in ['tile_00220.jpeg', 'tile_00505.jpeg']:
        if snippet_name in gt:
            image_path = images_dir / snippet_name
            if image_path.exists():
                gt_matrix = gt[snippet_name]["matrix_view"]["rows"]
                debug_snippet(str(image_path), gt_matrix, profiles, snippet_name)


if __name__ == "__main__":
    main()
