#!/usr/bin/env python3
"""Extract actual tile samples from Luna snippets using ground truth annotations."""

import cv2
import json
import os
import numpy as np


def _to_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Unable to read: {path}")
    return img


def _to_bgr(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Unable to read: {path}")
    return img


def extract_samples(snippet_path, ground_truth_data, output_dir="extracted_samples"):
    """Extract tile samples from snippet based on ground truth annotations."""
    
    os.makedirs(output_dir, exist_ok=True)
    
    gray_img = _to_gray(snippet_path)
    bgr_img = _to_bgr(snippet_path)
    img_height, img_width = gray_img.shape
    
    ROWS = 6
    tile_height = img_height // ROWS
    approx_cols = max(1, round(img_width / tile_height))
    tile_width = img_width // approx_cols
    
    samples = {0: [], 1: [], 2: [], "C": []}
    stats = {0: [], 1: [], 2: [], "C": []}
    
    # Extract all tiles from matrix
    matrix = ground_truth_data["matrix_view"]["rows"]
    
    for r in range(ROWS):
        for c in range(len(matrix[r])):
            tile_type = matrix[r][c]
            
            y1, y2 = r * tile_height, (r + 1) * tile_height
            x1, x2 = c * tile_width, (c + 1) * tile_width
            
            tile_gray = gray_img[y1:y2, x1:x2]
            tile_bgr = bgr_img[y1:y2, x1:x2]
            
            samples[tile_type].append(tile_gray)
            
            # Collect statistics
            mean_gray = tile_gray.mean()
            range_gray = tile_gray.max() - tile_gray.min()
            b_mean = tile_bgr[:,:,0].mean()
            g_mean = tile_bgr[:,:,1].mean()
            r_mean = tile_bgr[:,:,2].mean()
            
            stats[tile_type].append({
                'row': r, 'col': c,
                'gray_mean': mean_gray,
                'gray_range': range_gray,
                'b_mean': b_mean,
                'g_mean': g_mean,
                'r_mean': r_mean,
            })
    
    # Print statistics
    print(f"\nExtracted Tile Samples from {os.path.basename(snippet_path)}")
    print(f"Tile size: {tile_width}×{tile_height}")
    print("\n" + "="*100)
    print(f"{'Type':<6} | {'Count':<6} | {'Gray Mean':<15} | {'Gray Range':<15} | {'G-Channel':<15} | {'R-G Diff':<12}")
    print("="*100)
    
    for tile_type in [0, 1, 2, "C"]:
        if not stats[tile_type]:
            continue
        
        gray_means = [s['gray_mean'] for s in stats[tile_type]]
        gray_ranges = [s['gray_range'] for s in stats[tile_type]]
        g_means = [s['g_mean'] for s in stats[tile_type]]
        r_diffs = [s['g_mean'] - s['r_mean'] for s in stats[tile_type]]
        
        count = len(stats[tile_type])
        gray_mean_avg = np.mean(gray_means)
        gray_range_avg = np.mean(gray_ranges)
        g_mean_avg = np.mean(g_means)
        r_diff_avg = np.mean(r_diffs)
        
        type_name = {0: "Clear", 1: "Green", 2: "Dirt", "C": "Chest"}[tile_type]
        
        print(f"{type_name:<6} | {count:<6} | {gray_mean_avg:>6.1f}±{np.std(gray_means):>6.1f} | "
              f"{gray_range_avg:>6.1f}±{np.std(gray_ranges):>6.1f} | "
              f"{g_mean_avg:>6.1f}±{np.std(g_means):>6.1f} | "
              f"{r_diff_avg:>6.1f}±{np.std(r_diffs):>6.1f}")
    
    return samples, stats, (tile_width, tile_height)


def main():
    # Use ground truth
    with open("ground_truth_annotations.json") as f:
        gt = json.load(f)
    
    snippet_name = "tile_00000.jpeg"
    snippet_path = f"luna_map/Luna Scroll Viewer_files/{snippet_name}"
    
    samples, stats, tile_size = extract_samples(snippet_path, gt[snippet_name])
    
    # Print detailed analysis
    print("\n" + "="*100)
    print("DETAILED ANALYSIS FOR CLASSIFICATION TUNING")
    print("="*100)
    
    for tile_type in [0, 1, 2, "C"]:
        if not stats[tile_type]:
            continue
        
        type_name = {0: "Clear", 1: "Green", 2: "Dirt", "C": "Chest"}[tile_type]
        print(f"\n{type_name.upper()} TILES ({len(stats[tile_type])} samples):")
        print(f"  Grayscale - Mean: {np.mean([s['gray_mean'] for s in stats[tile_type]]):.1f}±{np.std([s['gray_mean'] for s in stats[tile_type]]):.1f}, "
              f"Range: {np.mean([s['gray_range'] for s in stats[tile_type]]):.1f}±{np.std([s['gray_range'] for s in stats[tile_type]]):.1f}")
        print(f"  Green channel: {np.mean([s['g_mean'] for s in stats[tile_type]]):.1f}±{np.std([s['g_mean'] for s in stats[tile_type]]):.1f}")
        print(f"  G-R difference: {np.mean([s['g_mean']-s['r_mean'] for s in stats[tile_type]]):.1f}±{np.std([s['g_mean']-s['r_mean'] for s in stats[tile_type]]):.1f}")
        
        # Show specific tiles
        print(f"  Positions: ", end="")
        for s in stats[tile_type]:
            print(f"[{s['row']},{s['col']}] ", end="")
        print()


if __name__ == "__main__":
    main()
