"""
Color-based tile classifier. Focuses on unique BGR signatures per tile type.
Tests on a single image to validate color-matching hypothesis.
"""

import cv2
import json
import numpy as np
from pathlib import Path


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
    }


def compute_template_color_profiles(template_dir):
    """Compute mean color profiles for each template class."""
    profiles = {0: None, 1: None, 2: None, 'C': None}
    
    templates_by_class = {
        0: ['bright_clear_tile.PNG', 'dim_clear_tile.PNG'],
        1: ['bright_green_tile.PNG', 'dim_green_tile.PNG'],
        2: ['bright_dirt_tile.PNG', 'dim_dirt_tile.PNG'],
        'C': ['bright_chest_tile.PNG', 'dim_chest_tile.PNG'],
    }
    
    for label, template_files in templates_by_class.items():
        all_stats = []
        for fname in template_files:
            fpath = Path(template_dir) / fname
            if fpath.exists():
                img = cv2.imread(str(fpath))
                if img is not None:
                    all_stats.append(extract_tile_color_stats(img))
        
        if all_stats:
            # Average across all variants
            profiles[label] = {
                'b_mean': np.mean([s['b_mean'] for s in all_stats]),
                'g_mean': np.mean([s['g_mean'] for s in all_stats]),
                'r_mean': np.mean([s['r_mean'] for s in all_stats]),
                'brightness': np.mean([s['brightness'] for s in all_stats]),
                'g_r_diff': np.mean([s['g_r_diff'] for s in all_stats]),
                'b_r_diff': np.mean([s['b_r_diff'] for s in all_stats]),
            }
    
    return profiles


def color_distance(stats1, stats2):
    """Compute weighted distance between two color stat vectors.
    
    G-R difference is the primary discriminator for grass vs. clear/dirt,
    so weight it heavily.
    """
    # Core RGB distance (normalized)
    rgb_diff = (
        ((stats1['r_mean'] - stats2['r_mean']) / 256.0) ** 2 +
        ((stats1['g_mean'] - stats2['g_mean']) / 256.0) ** 2 +
        ((stats1['b_mean'] - stats2['b_mean']) / 256.0) ** 2
    )
    
    # G-R difference is a key discriminator; weight it 3× more
    g_r_weight = 3.0
    g_r_diff = g_r_weight * ((stats1['g_r_diff'] - stats2['g_r_diff']) / 256.0) ** 2
    
    # Brightness as secondary cue
    brightness_diff = ((stats1['brightness'] - stats2['brightness']) / 256.0) ** 2
    
    total_dist = rgb_diff + g_r_diff + brightness_diff
    return np.sqrt(total_dist)


def classify_tile_by_color(tile_bgr, profiles):
    """Classify tile by matching its color stats to template profiles."""
    tile_stats = extract_tile_color_stats(tile_bgr)
    
    scores = {}
    for label, profile in profiles.items():
        if profile is None:
            scores[label] = float('inf')
        else:
            scores[label] = color_distance(tile_stats, profile)
    
    # Lowest distance wins
    best_label = min(scores, key=scores.get)
    best_distance = scores[best_label]
    
    # Normalize distance to confidence-like score (lower distance = higher confidence)
    # Max distance observed ~ 150, so confidence ~ 1 - (dist / 200)
    confidence = max(0.0, 1.0 - (best_distance / 200.0))
    
    return best_label, confidence


def segment_and_classify_single_snippet(image_path, profiles, debug=False):
    """Segment a snippet into 6 rows and classify each tile by color."""
    ROWS = 6
    
    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Unable to read: {image_path}")
    
    img_height, img_width = img_bgr.shape[:2]
    tile_height = img_height // ROWS
    approx_cols = max(1, round(img_width / tile_height))
    tile_width = img_width // approx_cols
    
    if debug:
        print(f"\nImage: {Path(image_path).name}")
        print(f"  Dimensions: {img_height}×{img_width}")
        print(f"  Tile size: ~{tile_height}×{tile_width} ({ROWS} rows × {approx_cols} cols)")
    
    matrix = []
    for r in range(ROWS):
        row_data = []
        for c in range(approx_cols):
            y1, y2 = r * tile_height, (r + 1) * tile_height
            x1, x2 = c * tile_width, (c + 1) * tile_width
            tile_bgr = img_bgr[y1:y2, x1:x2]
            
            label, conf = classify_tile_by_color(tile_bgr, profiles)
            row_data.append(label)
            
            if debug and c < 2:  # Print details for first 2 columns only
                stats = extract_tile_color_stats(tile_bgr)
                print(f"  [{r},{c}] BGR=({stats['b_mean']:.0f},{stats['g_mean']:.0f},{stats['r_mean']:.0f}) → {label} ({conf:.2f})")
        
        matrix.append(row_data)
    
    return matrix


def main():
    repo_root = Path(__file__).resolve().parents[1]
    template_dir = repo_root / "luna_map" / "tile_templates"
    images_dir = repo_root / "luna_map" / "Luna Scroll Viewer_files"
    snippet_name = "tile_00558.jpeg"
    
    image_path = images_dir / snippet_name
    
    if not image_path.exists():
        print(f"Error: {image_path} not found")
        return 1
    
    if not template_dir.exists():
        print(f"Error: {template_dir} not found")
        return 1
    
    # Compute template color profiles
    print("Computing template color profiles...")
    profiles = compute_template_color_profiles(template_dir)
    
    for label, prof in profiles.items():
        if prof:
            print(f"  Label {label}: RGB=({prof['r_mean']:.0f},{prof['g_mean']:.0f},{prof['b_mean']:.0f})")
    
    # Classify tile_00558
    print("\nClassifying tile_00558 using color matching...")
    predicted = segment_and_classify_single_snippet(str(image_path), profiles, debug=True)
    
    # Load ground truth
    gt_path = repo_root / "ground_truth_annotations.json"
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    
    gt_matrix = gt[snippet_name]["matrix_view"]["rows"]
    
    # Compare (normalize both to base mode: item labels → 1)
    import sys
    sys.path.insert(0, str(repo_root / "src"))
    from ground_truth_utils import normalize_matrix
    expected = normalize_matrix(gt_matrix, mode="base")
    predicted_norm = normalize_matrix(predicted, mode="base")
    
    # Print side-by-side comparison
    print("\n" + "="*80)
    print("COMPARISON: Color-Based vs Ground Truth")
    print("="*80)
    print(f"{'Row':<4} | {'Expected':<20} | {'Predicted':<20} | {'Match':<6}")
    print("-"*80)
    
    matches = 0
    total = 0
    for r in range(len(expected)):
        exp_str = ' '.join(str(x) for x in expected[r])
        pred_str = ' '.join(str(x) for x in predicted_norm[r])
        row_match = all(expected[r][c] == predicted_norm[r][c] for c in range(len(expected[r])))
        match_str = "✓" if row_match else "✗"
        print(f"{r:<4} | {exp_str:<20} | {pred_str:<20} | {match_str:<6}")
        
        for c in range(len(expected[r])):
            total += 1
            if expected[r][c] == predicted_norm[r][c]:
                matches += 1
    
    accuracy = 100.0 * matches / total if total else 0
    print("-"*80)
    print(f"Accuracy: {matches}/{total} = {accuracy:.2f}%")
    print("="*80)
    
    return 0 if accuracy >= 80.0 else 1


if __name__ == "__main__":
    import sys
    sys.exit(main())
