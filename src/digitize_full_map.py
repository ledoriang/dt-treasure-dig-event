"""
Full map digitization with terrain + item detection.
Processes all Luna Scroll Viewer snippets and generates complete 6×1000 map.
"""

import argparse
import json
import re
from pathlib import Path

from color_classifier_items import (
    classify_tile_with_items,
    extract_terrain_profiles_from_templates,
    extract_item_profiles_from_templates,
)
from color_classifier_terrain import compute_terrain_profiles
from digitise_luna_map_html import parse_image_order_from_html

import cv2


ROWS = 6


def digitize_image_snippet(image_path, terrain_profiles, item_profiles, terrain_template_profiles):
    """Digitize single image snippet with terrain + items."""
    try:
        bgr_img = cv2.imread(str(image_path))
        if bgr_img is None:
            raise ValueError(f"Failed to load: {image_path}")

        img_height, img_width = bgr_img.shape[:2]
        tile_height = img_height // ROWS
        approx_cols = max(1, round(img_width / tile_height))
        tile_width = img_width // approx_cols

        snippet_matrix = []
        for r in range(ROWS):
            row_data = []
            for c in range(approx_cols):
                y1, y2 = r * tile_height, (r + 1) * tile_height
                x1, x2 = c * tile_width, (c + 1) * tile_width
                tile_bgr = bgr_img[y1:y2, x1:x2]

                label = classify_tile_with_items(
                    tile_bgr,
                    terrain_profiles,
                    item_profiles,
                    terrain_template_profiles=terrain_template_profiles,
                )
                row_data.append(label)

            snippet_matrix.append(row_data)

        return snippet_matrix

    except Exception as e:
        print(f"  [ERROR] {e}")
        return None


def digitize_full_map(html_path, images_dir, template_dir, output_json, max_columns=1000):
    """
    Digitize entire Luna map from all snippets.
    """
    images_dir = Path(images_dir)
    template_dir = Path(template_dir)

    if not images_dir.exists():
        raise FileNotFoundError(f"Images dir not found: {images_dir}")

    print(f"[*] Loading templates from {template_dir}")
    gt_data = {}  # Empty GT data for profiles
    terrain_profiles = compute_terrain_profiles(images_dir, gt_data)
    item_profiles = extract_item_profiles_from_templates(template_dir)
    terrain_template_profiles = extract_terrain_profiles_from_templates(template_dir)

    print(f"[*] Terrain profiles: {list(terrain_profiles.keys())}")
    print(f"[*] Item profiles: {list(item_profiles.keys())}")
    print(f"[*] Template terrain labels: {list(terrain_template_profiles.keys())}")

    # Load ground truth for better terrain profiles
    repo_root = Path(html_path).parent.parent
    gt_path = repo_root / "ground_truth_annotations.json"
    if gt_path.exists():
        print(f"[*] Loading ground truth from {gt_path.name}")
        with gt_path.open("r", encoding="utf-8") as f:
            gt_data = json.load(f)
        terrain_profiles = compute_terrain_profiles(images_dir, gt_data)
        print(f"[OK] Built terrain profiles from {len(gt_data)} GT snippets")

    print(f"\n[*] Parsing HTML: {html_path}")
    ordered_images = parse_image_order_from_html(html_path, images_dir)

    if not ordered_images:
        raise RuntimeError("No snippet images found in HTML")

    print(f"[*] Found {len(ordered_images)} snippets\n")

    # Build global map
    global_map = [[] for _ in range(ROWS)]

    for i, image_path in enumerate(ordered_images, start=1):
        if len(global_map[0]) >= max_columns:
            print(f"[OK] Reached max columns ({max_columns}), stopping")
            break

        basename = Path(image_path).name
        print(f"[{i:3d}/{len(ordered_images)}] Processing {basename}...", end=" ", flush=True)

        snippet = digitize_image_snippet(
            image_path,
            terrain_profiles,
            item_profiles,
            terrain_template_profiles,
        )

        if snippet:
            snippet_cols = len(snippet[0])
            print(f"[OK] {snippet_cols} cols")

            # Add to global map
            for r in range(ROWS):
                global_map[r].extend(snippet[r])
        else:
            print("[SKIP]")

    # Trim to max_columns
    for r in range(ROWS):
        global_map[r] = global_map[r][:max_columns]

    # Output stats
    print(f"\n[*] Final Map Dimensions: {ROWS}x{len(global_map[0])}")

    # Count terrain types
    terrain_counts = {0: 0, 1: 0, 2: 0, "C": 0}
    item_counts = {"1B": 0, "1R": 0, "1S_blue": 0, "1S_gold": 0}

    for row in global_map:
        for cell in row:
            if cell in terrain_counts:
                terrain_counts[cell] += 1
            elif cell in item_counts:
                item_counts[cell] += 1

    print(f"\nTerrain Distribution:")
    print(f"  0 (Clear):  {terrain_counts[0]:6d} tiles")
    print(f"  1 (Grass):  {terrain_counts[1]:6d} tiles")
    print(f"  2 (Dirt):   {terrain_counts[2]:6d} tiles")
    print(f"  C (Chest):  {terrain_counts['C']:6d} tiles")

    if any(item_counts.values()):
        print(f"\nItem Distribution:")
        print(f"  1B (Bomb):        {item_counts['1B']:5d} tiles")
        print(f"  1R (Rocket):      {item_counts['1R']:5d} tiles")
        print(f"  1S_blue (BLUE):   {item_counts['1S_blue']:5d} tiles")
        print(f"  1S_gold (GOLD):   {item_counts['1S_gold']:5d} tiles")

    # Save output
    output_data = {
        "dimensions": {"rows": ROWS, "columns": len(global_map[0])},
        "terrain_counts": terrain_counts,
        "item_counts": item_counts,
        "map": global_map,
    }

    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2)

    print(f"\n[OK] Map saved to {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Digitize full Luna treasure map")
    parser.add_argument("--html", required=True, help="Path to Luna Scroll Viewer HTML")
    parser.add_argument("--images-dir", required=True, help="Path to images directory")
    parser.add_argument("--template-dir", required=True, help="Path to templates directory")
    parser.add_argument("--output", required=True, help="Output JSON file")
    parser.add_argument("--max-columns", type=int, default=1000, help="Max columns to digitize")

    args = parser.parse_args()

    digitize_full_map(
        args.html,
        args.images_dir,
        args.template_dir,
        args.output,
        max_columns=args.max_columns,
    )
