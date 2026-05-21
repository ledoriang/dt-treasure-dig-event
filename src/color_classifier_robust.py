"""
Improved color classifier using actual tile statistics from ground truth.
Builds robust color profiles that capture fog variations.
"""

import cv2
import json
import numpy as np
from pathlib import Path
from collections import defaultdict


def extract_tile_color_stats(tile_bgr):
    """Extract color statistics from a tile (BGR channels)."""
    b = tile_bgr[:, :, 0].astype(float)
    g = tile_bgr[:, :, 1].astype(float)
    r = tile_bgr[:, :, 2].astype(float)
    
    return {
        'b_mean': b.mean(),
        'g_mean': g.mean(),
        'r_mean': r.mean(),
        'brightness': (b.mean() + g.mean() + r.mean()) / 3.0,
        'g_r_diff': g.mean() - r.mean(),
        'b_r_diff': b.mean() - r.mean(),
        'r_std': r.std(),
        'g_std': g.std(),
        'b_std': b.std(),
    }


def build_profiles_from_ground_truth(images_dir, gt_data):
    """Build color profiles using actual tiles from ground-truth snippets."""
    ROWS = 6
    profiles = {0: [], 1: [], 2: [], 'C': []}
    
    for snippet_name, snippet_data in gt_data.items():
        if not (isinstance(snippet_name, str) and snippet_name.endswith(".jpeg")):
            continue
        
        image_path = images_dir / snippet_name
        if not image_path.exists():
            continue
        
        img_bgr = cv2.imread(str(image_path))
        if img_bgr is None:
            continue
        
        img_height, img_width = img_bgr.shape[:2]
        tile_height = img_height // ROWS
        approx_cols = max(1, round(img_width / tile_height))
        tile_width = img_width // approx_cols
        
        gt_matrix = snippet_data["matrix_view"]["rows"]
        cols = len(gt_matrix[0]) if gt_matrix else 0
        
        for r in range(ROWS):
            for c in range(cols):
                # Map ground truth label to base class
                label = gt_matrix[r][c]
                if isinstance(label, str):
                    if label.startswith("1"):
                        # Item labels map to 1 (grass)
                        label = 1
                    elif label == "C":
                        label = "C"
                    else:
                        label = int(label)
                
                if label not in profiles:
                    continue
                
                # Extract tile
                y1, y2 = r * tile_height, (r + 1) * tile_height
                x1, x2 = c * tile_width, (c + 1) * tile_width
                tile_bgr = img_bgr[y1:y2, x1:x2]
                
                stats = extract_tile_color_stats(tile_bgr)
                profiles[label].append(stats)
    
    # Compute mean profile for each class
    mean_profiles = {}
    for label, stats_list in profiles.items():
        if stats_list:
            mean_profiles[label] = {
                'b_mean': np.mean([s['b_mean'] for s in stats_list]),
                'g_mean': np.mean([s['g_mean'] for s in stats_list]),
                'r_mean': np.mean([s['r_mean'] for s in stats_list]),
                'brightness': np.mean([s['brightness'] for s in stats_list]),
                'g_r_diff': np.mean([s['g_r_diff'] for s in stats_list]),
                'b_r_diff': np.mean([s['b_r_diff'] for s in stats_list]),
                'r_std': np.mean([s['r_std'] for s in stats_list]),
                'g_std': np.mean([s['g_std'] for s in stats_list]),
                'b_std': np.mean([s['b_std'] for s in stats_list]),
            }
    
    return mean_profiles


def weighted_color_distance(stats1, stats2):
    """Compute weighted distance with emphasis on discriminative features."""
    # Normalize differences by expected variance
    rgb_diff = (
        ((stats1['r_mean'] - stats2['r_mean']) / max(1, stats1['r_std'] + stats2['r_std'])) ** 2 +
        ((stats1['g_mean'] - stats2['g_mean']) / max(1, stats1['g_std'] + stats2['g_std'])) ** 2 +
        ((stats1['b_mean'] - stats2['b_mean']) / max(1, stats1['b_std'] + stats2['b_std'])) ** 2
    )
    
    # G-R difference is the primary discriminator (weight heavily)
    g_r_weight = 4.0
    g_r_diff = g_r_weight * ((stats1['g_r_diff'] - stats2['g_r_diff']) / 50.0) ** 2
    
    # Brightness and B-R as secondary cues
    brightness_weight = 1.0
    brightness_diff = brightness_weight * ((stats1['brightness'] - stats2['brightness']) / 50.0) ** 2
    
    b_r_weight = 1.0
    b_r_diff = b_r_weight * ((stats1['b_r_diff'] - stats2['b_r_diff']) / 50.0) ** 2
    
    total = rgb_diff + g_r_diff + brightness_diff + b_r_diff
    return np.sqrt(max(0, total))


def classify_tile_by_color_robust(tile_bgr, profiles):
    """Classify tile using robust color matching."""
    tile_stats = extract_tile_color_stats(tile_bgr)
    
    scores = {}
    for label, profile in profiles.items():
        if profile is None:
            scores[label] = float('inf')
        else:
            scores[label] = weighted_color_distance(tile_stats, profile)
    
    best_label = min(scores, key=scores.get)
    best_distance = scores[best_label]
    confidence = max(0.0, 1.0 - (best_distance / 5.0))
    
    return best_label, confidence


def digitize_with_robust_color(image_path, profiles):
    """Digitize a snippet using robust color-based classification."""
    ROWS = 6
    
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Unable to read: {image_path}")
    
    img_height, img_width = img_bgr.shape[:2]
    tile_height = img_height // ROWS
    approx_cols = max(1, round(img_width / tile_height))
    tile_width = img_width // approx_cols
    
    matrix = []
    for r in range(ROWS):
        row_data = []
        for c in range(approx_cols):
            y1, y2 = r * tile_height, (r + 1) * tile_height
            x1, x2 = c * tile_width, (c + 1) * tile_width
            tile_bgr = img_bgr[y1:y2, x1:x2]
            
            label, conf = classify_tile_by_color_robust(tile_bgr, profiles)
            row_data.append(label)
        
        matrix.append(row_data)
    
    return matrix


def main():
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from ground_truth_utils import normalize_matrix
    
    repo_root = Path(__file__).resolve().parents[1]
    images_dir = repo_root / "luna_map" / "Luna Scroll Viewer_files"
    gt_path = repo_root / "ground_truth_annotations.json"
    
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    
    # Build profiles from actual ground-truth tiles
    print("Building color profiles from ground-truth snippets...")
    profiles = build_profiles_from_ground_truth(images_dir, gt)
    
    print("Profiles:")
    for label in [0, 1, 2, 'C']:
        if label in profiles and profiles[label]:
            prof = profiles[label]
            print(f"  Label {label}: RGB=({prof['r_mean']:6.1f}, {prof['g_mean']:6.1f}, {prof['b_mean']:6.1f}), G-R={prof['g_r_diff']:6.1f}")
    
    print("\nTesting robust color classifier:")
    print("="*80)
    
    total_matches = 0
    total_tiles = 0
    
    for snippet_name in sorted(gt.keys()):
        if not (isinstance(snippet_name, str) and snippet_name.endswith(".jpeg")):
            continue
        
        image_path = images_dir / snippet_name
        if not image_path.exists():
            continue
        
        try:
            predicted = digitize_with_robust_color(str(image_path), profiles)
            gt_matrix = gt[snippet_name]["matrix_view"]["rows"]
            expected = normalize_matrix(gt_matrix, mode="base")
            predicted_norm = normalize_matrix(predicted, mode="base")
            
            cols = len(expected[0])
            predicted_norm = [row[:cols] for row in predicted_norm]
            
            matches = sum(1 for r in range(len(expected)) for c in range(len(expected[r]))
                         if predicted_norm[r][c] == expected[r][c])
            tiles = 6 * cols
            
            accuracy = 100.0 * matches / tiles if tiles else 0
            total_matches += matches
            total_tiles += tiles
            
            print(f"{snippet_name:<20} {matches:2}/{tiles:2} = {accuracy:5.1f}%")
        
        except Exception as e:
            print(f"{snippet_name}: ERROR - {e}")
    
    print("="*80)
    overall = 100.0 * total_matches / total_tiles if total_tiles else 0
    print(f"{'OVERALL':<20} {total_matches:3}/{total_tiles:3} = {overall:5.1f}%")
    
    return 0 if overall >= 75.0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
