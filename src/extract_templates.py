#!/usr/bin/env python3
"""
Extract actual tile samples from Luna snippets to build better templates.
This creates more accurate templates by sampling known tile types from the actual map.
"""

import argparse
import cv2
import os
import json
import numpy as np
from pathlib import Path


def _to_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return img


def extract_sample_tiles(snippet_path, row_col_type_list):
    """
    Extract sample tiles from a snippet based on known row/col positions and their type.
    
    Args:
        snippet_path: Path to snippet image
        row_col_type_list: List of (row, col, tile_type) tuples
                          where tile_type is 0, 1, 2, or "C"
    """
    gray_img = _to_gray(snippet_path)
    img_height, img_width = gray_img.shape
    
    ROWS = 6
    tile_height = img_height // ROWS
    approx_cols = max(1, round(img_width / tile_height))
    tile_width = img_width // approx_cols
    
    samples = {0: [], 1: [], 2: [], "C": []}
    
    for row, col, tile_type in row_col_type_list:
        if not (0 <= row < ROWS and 0 <= col < approx_cols):
            print(f"  Skipping [{row},{col}]: out of bounds")
            continue
        
        y1, y2 = row * tile_height, (row + 1) * tile_height
        x1, x2 = col * tile_width, (col + 1) * tile_width
        tile_crop = gray_img[y1:y2, x1:x2]
        
        samples[tile_type].append(tile_crop)
        print(f"  Extracted [{row},{col}] as type {tile_type}: shape={tile_crop.shape}, range={tile_crop.min()}-{tile_crop.max()}")
    
    return samples, tile_height, tile_width


def main():
    parser = argparse.ArgumentParser(
        description="Extract known tile samples to build better templates."
    )
    parser.add_argument(
        "--snippet",
        required=True,
        help="Path to a snippet image",
    )
    parser.add_argument(
        "--samples",
        type=str,
        help="JSON file with sample specifications: {'tile_00001.jpeg': [[0, 0, 1], [5, 0, 'C'], ...]}",
    )
    
    args = parser.parse_args()
    
    if not args.samples:
        print("Error: --samples JSON file required")
        print("Format: {'tile_00001.jpeg': [[row, col, type], ...], ...}")
        print("Types: 0 (clear), 1 (green), 2 (dirt), 'C' (chest)")
        return
    
    with open(args.samples, 'r') as f:
        sample_spec = json.load(f)
    
    snippet_basename = os.path.basename(args.snippet)
    if snippet_basename not in sample_spec:
        print(f"Error: {snippet_basename} not in samples spec")
        return
    
    print(f"\nExtracting tiles from {snippet_basename}:")
    samples, tile_h, tile_w = extract_sample_tiles(args.snippet, sample_spec[snippet_basename])
    
    print(f"\nTile dimensions: {tile_w}x{tile_h}")
    print(f"\nSummary:")
    for tile_type in [0, 1, 2, "C"]:
        count = len(samples[tile_type])
        if count > 0:
            means = [np.mean(s) for s in samples[tile_type]]
            print(f"  Type {tile_type}: {count} samples, mean brightness: {np.mean(means):.1f}")
    
    return samples


if __name__ == "__main__":
    main()
