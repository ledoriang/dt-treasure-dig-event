"""
Template boundary detection and removal.
Automatically crops templates to extract only the inner tile content,
removing the surrounding boundary that matches open tile color.
"""

import cv2
import numpy as np
from pathlib import Path


def detect_and_crop_inner_tile(template_img, margin_percent=10):
    """
    Detect the inner tile content by finding the core region.
    
    Strategy: Find the boundary by looking for color discontinuities.
    The boundary will be a different color than the tile content.
    """
    if template_img is None or template_img.size == 0:
        return None
    
    h, w = template_img.shape[:2]
    
    # Convert to HSV for better edge detection
    hsv = cv2.cvtColor(template_img, cv2.COLOR_BGR2HSV)
    
    # Find the most common color in the center (tile core)
    center_h, center_w = h // 2, w // 2
    margin = max(h, w) // 6
    
    center_region = template_img[
        max(0, center_h - margin):min(h, center_h + margin),
        max(0, center_w - margin):min(w, center_w + margin)
    ]
    
    # Get dominant tile color (avoid pure boundaries)
    if center_region.size > 0:
        # Use median color to be robust to boundaries
        tile_color = cv2.medianBlur(center_region, 5)
        median_color = np.median(tile_color, axis=(0, 1))
    else:
        median_color = np.median(template_img, axis=(0, 1))
    
    # Find all pixels that are "close" to the tile color (within a tolerance)
    # to detect where the tile boundary is
    lower_color = median_color - 30
    upper_color = median_color + 30
    
    mask = cv2.inRange(template_img, lower_color.astype(np.uint8), upper_color.astype(np.uint8))
    
    # Find contours of the tile region
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        # Find the largest contour (should be the tile)
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w_c, h_c = cv2.boundingRect(largest_contour)
        
        # Add a small padding to capture tile edges
        padding = 5
        x = max(0, x - padding)
        y = max(0, y - padding)
        x2 = min(w, x + w_c + 2 * padding)
        y2 = min(h, y + h_c + 2 * padding)
        
        cropped = template_img[y:y2, x:x2]
        if cropped.size > 0:
            return cropped
    
    # Fallback: crop to inner region by percentage
    margin_px = max(h, w) * margin_percent // 100
    cropped = template_img[margin_px:h-margin_px, margin_px:w-margin_px]
    
    return cropped if cropped.size > 0 else template_img


def analyze_template_boundaries(template_dir):
    """Analyze templates to show boundary removal effect."""
    print("Template Boundary Analysis")
    print("="*80)
    
    template_files = sorted(Path(template_dir).glob("*.PNG"))
    
    for fpath in template_files:
        original = cv2.imread(str(fpath))
        if original is None:
            continue
        
        cropped = detect_and_crop_inner_tile(original)
        
        # Compute color stats
        orig_mean = original.mean(axis=(0, 1))
        crop_mean = cropped.mean(axis=(0, 1)) if cropped is not None else orig_mean
        
        orig_h, orig_w = original.shape[:2]
        crop_h, crop_w = cropped.shape[:2] if cropped is not None else (0, 0)
        
        print(f"\n{fpath.name}")
        print(f"  Original: {orig_h:3}×{orig_w:3}, RGB=({orig_mean[2]:.0f},{orig_mean[1]:.0f},{orig_mean[0]:.0f})")
        print(f"  Cropped:  {crop_h:3}×{crop_w:3}, RGB=({crop_mean[2]:.0f},{crop_mean[1]:.0f},{crop_mean[0]:.0f})")
        
        if crop_h > 0 and crop_w > 0:
            crop_percent = 100.0 * (crop_h * crop_w) / (orig_h * orig_w)
            print(f"  Retained: {crop_percent:.0f}% of pixels")


def main():
    repo_root = Path(__file__).resolve().parents[1]
    template_dir = repo_root / "luna_map" / "tile_templates"
    
    if not template_dir.exists():
        print(f"Template directory not found: {template_dir}")
        return 1
    
    analyze_template_boundaries(template_dir)
    
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
