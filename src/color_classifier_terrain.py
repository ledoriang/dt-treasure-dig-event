"""
Simplified color classifier: focus on terrain (0, 1, 2), detect chest separately.
Treats 0 and C as functionally equivalent for pathfinding (both cost 0 shovels).
"""

import cv2
import json
import numpy as np
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))

# Import boundary removal function
from template_boundary_analysis import detect_and_crop_inner_tile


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
    }


def compute_terrain_profiles(images_dir, gt_data):
    """Build profiles for terrain only (0=clear, 1=grass, 2=dirt)."""
    ROWS = 6
    profiles = {0: [], 1: [], 2: []}
    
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
                # Map to terrain class
                label = gt_matrix[r][c]
                if isinstance(label, str):
                    if label.startswith("1"):
                        label = 1  # Item on grass → grass
                    elif label == "C":
                        continue  # Skip chest for now
                    else:
                        label = int(label)
                
                if label not in [0, 1, 2]:
                    continue
                
                # Extract tile
                y1, y2 = r * tile_height, (r + 1) * tile_height
                x1, x2 = c * tile_width, (c + 1) * tile_width
                tile_bgr = img_bgr[y1:y2, x1:x2]
                
                stats = extract_tile_color_stats(tile_bgr)
                profiles[label].append(stats)
    
    # Compute mean and std for each terrain class
    terrain_profiles = {}
    for label in [0, 1, 2]:
        stats_list = profiles[label]
        if stats_list:
            terrain_profiles[label] = {
                'r_mean': np.mean([s['r_mean'] for s in stats_list]),
                'g_mean': np.mean([s['g_mean'] for s in stats_list]),
                'b_mean': np.mean([s['b_mean'] for s in stats_list]),
                'brightness': np.mean([s['brightness'] for s in stats_list]),
                'g_r_diff': np.mean([s['g_r_diff'] for s in stats_list]),
                'r_std': np.std([s['r_mean'] for s in stats_list]),
                'g_std': np.std([s['g_mean'] for s in stats_list]),
                'b_std': np.std([s['b_mean'] for s in stats_list]),
            }
    
    return terrain_profiles


def terrain_color_distance(tile_stats, profile):
    """Distance metric emphasizing G-R for terrain discrimination."""
    # G-R is the primary discriminator (grass has positive G-R, others negative)
    # Increased weight to 5.0 for better grass discrimination
    g_r_diff = (tile_stats['g_r_diff'] - profile['g_r_diff']) / 18.0
    
    # RGB distance as secondary
    r_diff = (tile_stats['r_mean'] - profile['r_mean']) / 45.0
    g_diff = (tile_stats['g_mean'] - profile['g_mean']) / 45.0
    b_diff = (tile_stats['b_mean'] - profile['b_mean']) / 45.0
    
    dist = (5.0 * g_r_diff ** 2 +  # Increased from 4.0
            0.8 * (r_diff ** 2 + g_diff ** 2 + b_diff ** 2))  # Slightly reduced
    
    return np.sqrt(max(0, dist))


def classify_terrain_tile(tile_bgr, terrain_profiles):
    """Classify tile as terrain only (0, 1, 2), with fallback for ambiguous cases."""
    tile_stats = extract_tile_color_stats(tile_bgr)
    
    # Classify as terrain
    scores = {}
    for label in [0, 1, 2]:
        if label in terrain_profiles:
            scores[label] = terrain_color_distance(tile_stats, terrain_profiles[label])
    
    best_label = min(scores, key=scores.get)
    best_score = scores[best_label]
    
    # Fallback: if classification is ambiguous (close scores), use brightness heuristic
    # This handles edge cases like heavily fogged tiles with unusual colors
    second_best_label = min((k for k in scores if k != best_label), key=scores.get)
    second_best_score = scores[second_best_label]
    
    # If scores are very close (within 10%), use brightness as tiebreaker
    if best_score > 0 and abs(best_score - second_best_score) < 0.1 * max(best_score, 0.1):
        # Very ambiguous: use brightness heuristic
        brightness = tile_stats['brightness']
        if brightness < 105:  # Very dark → likely clear (fogged)
            return 0
        elif brightness > 155:  # Very bright → likely dirt
            return 2
        else:  # Mid-range → likely grass
            return 1
    
    return best_label


def digitize_terrain_only(image_path, terrain_profiles):
    """Digitize snippet focusing on terrain (0, 1, 2)."""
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
            
            label = classify_terrain_tile(tile_bgr, terrain_profiles)
            row_data.append(label)
        
        matrix.append(row_data)
    
    return matrix


def main():
    from ground_truth_utils import normalize_matrix
    
    repo_root = Path(__file__).resolve().parents[1]
    images_dir = repo_root / "luna_map" / "Luna Scroll Viewer_files"
    gt_path = repo_root / "ground_truth_annotations.json"
    
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    
    # Build terrain profiles (0, 1, 2 only)
    print("Building terrain-only color profiles...")
    terrain_profiles = compute_terrain_profiles(images_dir, gt)
    
    print("Profiles:")
    for label in [0, 1, 2]:
        if label in terrain_profiles:
            prof = terrain_profiles[label]
            print(f"  Label {label}: RGB=({prof['r_mean']:6.1f}, {prof['g_mean']:6.1f}, {prof['b_mean']:6.1f}), G-R={prof['g_r_diff']:6.1f}")
    
    print("\nTesting terrain-focused color classifier:")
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
            predicted = digitize_terrain_only(str(image_path), terrain_profiles)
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
    sys.exit(main())
