"""Test color-based classifier across all ground-truth snippets."""

import json
import sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent))

from color_classifier_test import segment_and_classify_single_snippet, compute_template_color_profiles
from ground_truth_utils import normalize_matrix


def main():
    repo_root = Path(__file__).resolve().parents[1]
    template_dir = repo_root / "luna_map" / "tile_templates"
    images_dir = repo_root / "luna_map" / "Luna Scroll Viewer_files"
    gt_path = repo_root / "ground_truth_annotations.json"
    
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)
    
    profiles = compute_template_color_profiles(template_dir)
    
    print("Testing color-based classifier across all ground-truth snippets")
    print("="*80)
    
    total_matches = 0
    total_tiles = 0
    error_counts = Counter()
    snippet_results = []
    
    for snippet_name in sorted(gt.keys()):
        if not (isinstance(snippet_name, str) and snippet_name.endswith(".jpeg")):
            continue
        
        image_path = images_dir / snippet_name
        if not image_path.exists():
            print(f"{snippet_name}: MISSING IMAGE")
            continue
        
        try:
            predicted = segment_and_classify_single_snippet(str(image_path), profiles, debug=False)
            gt_matrix = gt[snippet_name]["matrix_view"]["rows"]
            expected = normalize_matrix(gt_matrix, mode="base")
            predicted_norm = normalize_matrix(predicted, mode="base")
            
            # Trim predicted to expected size
            cols = len(expected[0])
            predicted_norm = [row[:cols] for row in predicted_norm]
            
            matches = 0
            tiles = 0
            for r in range(len(expected)):
                for c in range(len(expected[r])):
                    tiles += 1
                    if predicted_norm[r][c] == expected[r][c]:
                        matches += 1
                    else:
                        error_counts[(str(expected[r][c]), str(predicted_norm[r][c]))] += 1
            
            accuracy = 100.0 * matches / tiles if tiles else 0
            total_matches += matches
            total_tiles += tiles
            snippet_results.append((snippet_name, matches, tiles, accuracy))
            print(f"{snippet_name:<20} {matches:2}/{tiles:2} = {accuracy:5.1f}%")
        
        except Exception as e:
            print(f"{snippet_name}: ERROR - {e}")
    
    print("="*80)
    overall = 100.0 * total_matches / total_tiles if total_tiles else 0
    print(f"{'OVERALL':<20} {total_matches:3}/{total_tiles:3} = {overall:5.1f}%")
    print("="*80)
    
    print("\nTop error transitions:")
    for (exp, pred), count in error_counts.most_common(10):
        print(f"  {exp}→{pred}: {count}")
    
    return 0 if overall >= 75.0 else 1


if __name__ == "__main__":
    sys.exit(main())
