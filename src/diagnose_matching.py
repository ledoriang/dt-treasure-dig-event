#!/usr/bin/env python3
"""
Diagnostic tool to visualize tile matching and understand classification issues.
Helps identify lighting/visibility variations causing mismatches.
"""

import argparse
import cv2
import json
import os
from pathlib import Path


def _normalize_gray(img):
    """Simple histogram equalization."""
    return cv2.equalizeHist(img)


def _normalize_gray_clahe(img):
    """CLAHE (Contrast Limited Adaptive Histogram Equalization) for better local contrast."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


def _to_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return img


def analyze_snippet_tile(snippet_path, row, col, tile_height, tile_width, templates_dir):
    """Analyze a single tile's matching scores against all templates."""
    
    gray_img = _to_gray(snippet_path)
    
    # Extract tile region
    y1, y2 = row * tile_height, (row + 1) * tile_height
    x1, x2 = col * tile_width, (col + 1) * tile_width
    tile_crop = gray_img[y1:y2, x1:x2]
    
    # Try both normalization methods
    tile_norm_hist = _normalize_gray(tile_crop)
    tile_norm_clahe = _normalize_gray_clahe(tile_crop)
    
    print(f"\n=== Tile [{row},{col}] ===")
    print(f"Tile shape: {tile_crop.shape}")
    print(f"Tile value range: {tile_crop.min()}-{tile_crop.max()} (mean: {tile_crop.mean():.1f})")
    print(f"After histogram eq: {tile_norm_hist.min()}-{tile_norm_hist.max()} (mean: {tile_norm_hist.mean():.1f})")
    print(f"After CLAHE: {tile_norm_clahe.min()}-{tile_norm_clahe.max()} (mean: {tile_norm_clahe.mean():.1f})")
    
    # Load all templates and test matching
    templates = {0: [], 1: [], 2: [], "C": []}
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    
    for filename in sorted(os.listdir(templates_dir)):
        lower = filename.lower()
        if not lower.endswith(valid_ext):
            continue
        
        full_path = os.path.join(templates_dir, filename)
        label = None
        if "chest" in lower:
            label = "C"
        elif "dirt" in lower:
            label = 2
        elif "green" in lower:
            label = 1
        elif "clear" in lower or "open" in lower:
            label = 0
        
        if label is not None:
            template = _to_gray(full_path)
            resized = cv2.resize(template, (tile_crop.shape[1], tile_crop.shape[0]), interpolation=cv2.INTER_AREA)
            templates[label].append((filename, resized))
    
    # Test matching with both preprocessing methods
    print("\n--- Histogram Equalization Method ---")
    for label in [0, 1, 2, "C"]:
        scores = []
        for template_name, template_img in templates[label]:
            template_norm = _normalize_gray(template_img)
            res = cv2.matchTemplate(tile_norm_hist, template_norm, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            scores.append((template_name, max_val))
        
        if scores:
            best_name, best_score = max(scores, key=lambda x: x[1])
            print(f"  Label {label}: {best_name:30s} score={best_score:.4f} (all: {[f'{s[1]:.3f}' for s in scores]})")
    
    print("\n--- CLAHE Method ---")
    for label in [0, 1, 2, "C"]:
        scores = []
        for template_name, template_img in templates[label]:
            template_clahe = _normalize_gray_clahe(template_img)
            res = cv2.matchTemplate(tile_norm_clahe, template_clahe, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)
            scores.append((template_name, max_val))
        
        if scores:
            best_name, best_score = max(scores, key=lambda x: x[1])
            print(f"  Label {label}: {best_name:30s} score={best_score:.4f} (all: {[f'{s[1]:.3f}' for s in scores]})")


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose tile matching issues and visibility problems."
    )
    parser.add_argument(
        "--snippet",
        required=True,
        help="Path to a snippet image (e.g., tile_00001.jpeg)",
    )
    parser.add_argument(
        "--templates",
        required=True,
        help="Path to templates directory",
    )
    parser.add_argument(
        "--tile",
        type=int,
        nargs=2,
        metavar=("ROW", "COL"),
        help="Specific tile to analyze (row col). If not provided, analyzes all tiles.",
    )
    
    args = parser.parse_args()
    
    # Determine snippet dimensions
    snippet_img = _to_gray(args.snippet)
    img_height, img_width = snippet_img.shape
    
    ROWS = 6
    tile_height = img_height // ROWS
    approx_cols = max(1, round(img_width / tile_height))
    tile_width = img_width // approx_cols
    
    print(f"Snippet: {os.path.basename(args.snippet)}")
    print(f"Image size: {img_width}x{img_height}")
    print(f"Tile size: {tile_width}x{tile_height}")
    print(f"Grid: 6 rows x {approx_cols} columns")
    
    if args.tile:
        row, col = args.tile
        if 0 <= row < ROWS and 0 <= col < approx_cols:
            analyze_snippet_tile(args.snippet, row, col, tile_height, tile_width, args.templates)
        else:
            print(f"Error: Tile [{row},{col}] out of bounds (6x{approx_cols})")
    else:
        # Analyze all tiles
        for r in range(ROWS):
            for c in range(approx_cols):
                analyze_snippet_tile(args.snippet, r, c, tile_height, tile_width, args.templates)


if __name__ == "__main__":
    main()
