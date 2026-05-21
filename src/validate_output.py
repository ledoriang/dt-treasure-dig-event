#!/usr/bin/env python3
"""
Validate digitizer output against ground truth annotations.
Shows misclassifications and helps identify patterns for algorithm improvement.
"""

import json
import argparse
import sys
from collections import defaultdict

from ground_truth_utils import normalize_matrix


def validate_tile(predicted, ground_truth, snippet_name, mode="base"):
    """Compare predicted vs ground truth and generate report."""
    
    if snippet_name not in ground_truth:
        print(f"Error: {snippet_name} not in ground truth")
        return None
    
    gt = ground_truth[snippet_name]
    gt_matrix = gt["matrix_view"]["rows"]

    gt_matrix = normalize_matrix(gt_matrix, mode=mode)
    predicted = normalize_matrix(predicted, mode=mode)
    
    print(f"\n{'='*80}")
    print(f"VALIDATION: {snippet_name}")
    print(f"{'='*80}")
    print(f"Ground Truth: {len(gt_matrix)} rows × {len(gt_matrix[0])} columns")
    print(f"Predicted:   {len(predicted)} rows × {len(predicted[0])} columns")
    
    if len(predicted) != len(gt_matrix):
        print(f"ERROR: Row count mismatch!")
        return None
    
    # Only validate up to the number of columns in ground truth
    pred_cols = len(predicted[0])
    gt_cols = len(gt_matrix[0])
    
    if pred_cols < gt_cols:
        print(f"ERROR: Predicted has fewer columns ({pred_cols}) than ground truth ({gt_cols})")
        return None
    
    # Truncate predicted to ground truth size if needed
    if pred_cols > gt_cols:
        print(f"INFO: Predicted has {pred_cols} columns, ground truth has {gt_cols}. Validating first {gt_cols} columns only.")
        predicted = [row[:gt_cols] for row in predicted]
    
    # Compare tile by tile
    mismatches = []
    matches = 0
    total = 0
    
    for r in range(len(gt_matrix)):
        for c in range(len(gt_matrix[0])):
            total += 1
            gt_val = gt_matrix[r][c]
            pred_val = predicted[r][c]
            
            if gt_val == pred_val:
                matches += 1
            else:
                mismatches.append({
                    'row': r,
                    'col': c,
                    'expected': gt_val,
                    'predicted': pred_val
                })
    
    # Print summary
    accuracy = (matches / total * 100) if total > 0 else 0
    print(f"\nAccuracy: {matches}/{total} ({accuracy:.1f}%)")
    print(f"Errors: {len(mismatches)}")
    
    # Print detailed mismatches
    if mismatches:
        print(f"\n{'Mismatches:':^80}")
        print("-" * 80)
        print(f"{'Pos':<8} {'Expected':<12} {'Predicted':<12} {'Error Type':<20}")
        print("-" * 80)
        
        error_types = defaultdict(int)
        for mm in mismatches:
            r, c = mm['row'], mm['col']
            exp = mm['expected']
            pred = mm['predicted']
            error_type = f"{exp}→{pred}"
            
            error_types[error_type] += 1
            print(f"[{r},{c}]  {str(exp):<12} {str(pred):<12} {error_type:<20}")
        
        print("-" * 80)
        print(f"\n{'Error Summary':^80}")
        print("-" * 80)
        for error_type, count in sorted(error_types.items(), key=lambda x: -x[1]):
            print(f"  {error_type}: {count} occurrences")
    
    # Print matrices side-by-side
    print(f"\n{'Detailed Comparison':^80}")
    print("-" * 80)
    print(f"{'Row':<4} | {'Ground Truth':<20} | {'Predicted':<20} | {'Match':<8}")
    print("-" * 80)
    
    for r in range(len(gt_matrix)):
        gt_row_str = ' '.join(str(x) for x in gt_matrix[r])
        pred_row_str = ' '.join(str(x) for x in predicted[r])
        row_matches = all(gt_matrix[r][c] == predicted[r][c] for c in range(len(gt_matrix[r])))
        match_str = "✓" if row_matches else "✗"
        
        print(f"{r:<4} | {gt_row_str:<20} | {pred_row_str:<20} | {match_str:<8}")
    
    return {
        'accuracy': accuracy,
        'matches': matches,
        'total': total,
        'errors': len(mismatches),
        'mismatches': mismatches,
        'error_types': dict(error_types)
    }


def main():
    parser = argparse.ArgumentParser(
        description="Validate digitizer output against ground truth"
    )
    parser.add_argument(
        "--predicted",
        required=True,
        help="Path to predicted output JSON (e.g., map_test.json)",
    )
    parser.add_argument(
        "--ground-truth",
        default="ground_truth_annotations.json",
        help="Path to ground truth annotations file",
    )
    parser.add_argument(
        "--snippet",
        help="Only validate specific snippet (e.g., 'tile_00000.jpeg'). If omitted, validates all.",
    )
    parser.add_argument(
        "--mode",
        choices=["base", "strict"],
        default="base",
        help=(
            "Comparison mode: base maps grass item labels (1B/1R/1S_blue/1S_gold) to 1; "
            "strict compares raw labels exactly."
        ),
    )
    
    args = parser.parse_args()
    
    # Load files
    try:
        with open(args.predicted) as f:
            predicted_data = json.load(f)
        print(f"Loaded predicted: {args.predicted}")
    except Exception as e:
        print(f"Error loading predicted: {e}")
        return 1
    
    try:
        with open(args.ground_truth) as f:
            ground_truth = json.load(f)
        print(f"Loaded ground truth: {args.ground_truth}")
    except Exception as e:
        print(f"Error loading ground truth: {e}")
        return 1
    
    # The predicted data should be a 6×N matrix
    if not isinstance(predicted_data, list) or len(predicted_data) != 6:
        print("Error: Predicted data should be a 6×N matrix (6 rows)")
        return 1
    
    # Validate
    if args.snippet:
        result = validate_tile(predicted_data, ground_truth, args.snippet, mode=args.mode)
    else:
        # Validate first snippet with ground truth
        snippets = [k for k in ground_truth.keys() if k.endswith('.jpeg')]
        if not snippets:
            print("Error: No JPEG snippets in ground truth")
            return 1
        
        result = validate_tile(predicted_data, ground_truth, snippets[0], mode=args.mode)
    
    if result:
        print(f"\n{'Summary':^80}")
        print(f"Accuracy: {result['accuracy']:.1f}%")
        print(f"Correct: {result['matches']}/{result['total']}")
        print(f"Errors: {result['errors']}")
        
        return 0 if result['accuracy'] == 100.0 else 1
    
    return 1


if __name__ == "__main__":
    sys.exit(main())
