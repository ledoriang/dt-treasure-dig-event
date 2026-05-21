import argparse
import json
import os
import re

import cv2
import numpy as np


ROWS = 6
DEFAULT_MAX_COLUMNS = 1000


def _normalize_gray(img):
    # Histogram equalization makes bright/dim variants more comparable.
    return cv2.equalizeHist(img)


def _to_gray(path):
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return img


def _to_bgr(path):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    return img


def load_templates(template_dir):
    """Load tile templates. Supports single-file and variant-folder layouts.

    Tile classifications (shovel cost in game):
    - 0 (open/cleared): 0 shovels required
    - 1 (green): 1 shovel required
    - 2 (dirt): 2 shovels required
    - C (chest): 0 shovels required (contains loot)

    Legacy single-file support:
    - template_open.jpg   -> 0
    - template_green.jpg  -> 1
    - template_dirt.jpg   -> 2
    - template_chest.jpg  -> "C"

    Variant folder support (e.g. bright_/dim_ variants):
    - any filename containing "clear" or "open"  -> 0
    - any filename containing "green"             -> 1
    - any filename containing "dirt"              -> 2
    - any filename containing "chest"             -> "C"
    """
    templates = {0: [], 1: [], 2: [], "C": []}

    # 1) Try loading all variant images from the directory by keyword.
    valid_ext = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    for filename in os.listdir(template_dir):
        lower = filename.lower()
        if not lower.endswith(valid_ext):
            continue

        full_path = os.path.join(template_dir, filename)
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
            templates[label].append(_to_gray(full_path))

    # 2) Fallback to legacy single names if needed.
    template_paths = {
        0: os.path.join(template_dir, "template_open.jpg"),
        1: os.path.join(template_dir, "template_green.jpg"),
        2: os.path.join(template_dir, "template_dirt.jpg"),
        "C": os.path.join(template_dir, "template_chest.jpg"),
    }
    for tile_type, path in template_paths.items():
        if os.path.exists(path) and not templates[tile_type]:
            templates[tile_type].append(_to_gray(path))

    required = [1, 2, "C"]
    missing = [k for k in required if not templates[k]]
    if missing:
        raise FileNotFoundError(
            "Missing required template files in template dir: "
            + ", ".join(template_paths[k] for k in missing)
        )

    return templates


def parse_image_order_from_html(html_path, images_dir):
    """Extract image stitching order from the saved viewer HTML."""
    with open(html_path, "r", encoding="utf-8", errors="ignore") as f:
        html = f.read()

    # Saved HTML contains references like tile_00000.jpeg in one long line.
    names = re.findall(r"tile_\d{5}\.jpeg", html)

    ordered_unique = []
    seen = set()
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered_unique.append(name)

    image_paths = []
    for name in ordered_unique:
        path = os.path.join(images_dir, name)
        if os.path.exists(path):
            image_paths.append(path)

    if image_paths:
        return image_paths

    # Fallback: numeric sort if HTML parse fails.
    all_images = [
        f
        for f in os.listdir(images_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]
    all_images.sort()
    return [os.path.join(images_dir, f) for f in all_images]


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


def terrain_color_distance(tile_stats, profile):
    """Distance metric emphasizing G-R for terrain discrimination."""
    # G-R is the primary discriminator (grass has positive G-R, others negative)
    g_r_diff = (tile_stats['g_r_diff'] - profile['g_r_diff']) / 18.0
    
    # RGB distance as secondary
    r_diff = (tile_stats['r_mean'] - profile['r_mean']) / 45.0
    g_diff = (tile_stats['g_mean'] - profile['g_mean']) / 45.0
    b_diff = (tile_stats['b_mean'] - profile['b_mean']) / 45.0
    
    dist = (5.0 * g_r_diff ** 2 + 0.8 * (r_diff ** 2 + g_diff ** 2 + b_diff ** 2))
    return np.sqrt(max(0, dist))


def classify_tile_by_color(tile_bgr, terrain_profiles):
    """Classify tile using color-based matching (0, 1, 2, or C)."""
    tile_stats = extract_tile_color_stats(tile_bgr)
    
    # Classify as terrain
    scores = {}
    for label in [0, 1, 2]:
        if label in terrain_profiles:
            scores[label] = terrain_color_distance(tile_stats, terrain_profiles[label])
    
    best_label = min(scores, key=scores.get)
    best_score = scores[best_label]
    
    # Fallback: if classification is ambiguous, use brightness heuristic
    second_best_label = min((k for k in scores if k != best_label), key=scores.get)
    second_best_score = scores[second_best_label]
    
    # If scores are very close, use brightness as tiebreaker
    if best_score > 0 and abs(best_score - second_best_score) < 0.1 * max(best_score, 0.1):
        brightness = tile_stats['brightness']
        if brightness < 105:
            return 0
        elif brightness > 155:
            return 2
        else:
            return 1
    
    return best_label
    """
    Hybrid classification: template matching + color + brightness.
    
    Template match score is primary (0.7 weight), color and brightness are secondary (0.15 each).
    Calibrated from 60 ground truth tiles with fog/visibility variants.
    """
    result = classify_tile(tile_crop, templates, min_confidence)
    label, score = result
    
    if tile_crop_bgr is None or label == "C":
        # For chest or no color data, use template match directly
        return label, score
    
    # Analyze color channels
    b_channel = tile_crop_bgr[:,:,0].astype(float).mean()
    g_channel = tile_crop_bgr[:,:,1].astype(float).mean()
    r_channel = tile_crop_bgr[:,:,2].astype(float).mean()
    
    overall_brightness = (b_channel + g_channel + r_channel) / 3.0
    g_r_diff = g_channel - r_channel
    
    # Build candidate scores: [0, 1, 2]
    # Start with template score as base (penalizing non-match labels)
    candidate_scores = {
        0: score if label == 0 else (score - 0.15),
        1: score if label == 1 else (score - 0.15),
        2: score if label == 2 else (score - 0.15),
    }
    
    # Color bonus (G-R signal)
    # G-R > 15: boost green
    # G-R < -22: boost clear over dirt
    # G-R in -22 to +5: use brightness
    if g_r_diff > 15:
        candidate_scores[1] += 0.15  # Strong green signal
        candidate_scores[0] -= 0.08
        candidate_scores[2] -= 0.08
    elif g_r_diff > 5:
        candidate_scores[1] += 0.08
        candidate_scores[0] -= 0.04
    elif g_r_diff < -22:
        # Very negative: more likely clear than dirt
        candidate_scores[0] += 0.10
        candidate_scores[2] -= 0.05
    elif g_r_diff < -10:
        # Moderate negative: slight clear preference
        candidate_scores[0] += 0.05
    
    # Brightness bonus (robustness to fog)
    # Dirt is brighter (mean 143, Q2 135) than clear (mean 121, Q2 118)
    # Green is mid (mean 135, Q2 123)
    if overall_brightness > 145:
        # Very bright: likely dirt or bright green
        candidate_scores[2] += 0.12
        candidate_scores[1] += 0.05
        candidate_scores[0] -= 0.10
    elif overall_brightness > 135:
        # Bright: could be dirt or green
        candidate_scores[2] += 0.08
        candidate_scores[1] += 0.05
        candidate_scores[0] -= 0.08
    elif overall_brightness < 115:
        # Dim: likely clear
        candidate_scores[0] += 0.10
        candidate_scores[1] -= 0.08
        candidate_scores[2] -= 0.05
    elif overall_brightness < 125:
        # Low-mid: slight clear preference
        candidate_scores[0] += 0.05
        candidate_scores[1] -= 0.03
    
    # Chest detection guardrail: very dark alone is not enough.
    # Require the base classifier to already lean chest before forcing C,
    # otherwise dark fogged clears can be mislabeled as chest.
    if overall_brightness < 95 and label == "C" and score >= max(min_confidence, 0.18):
        return "C", score + 0.15
    
    # Select best candidate
    best_label = max(candidate_scores, key=candidate_scores.get)
    best_score = candidate_scores[best_label]

    # Bias against overusing clear (0): if a non-clear class is close in score,
    # prefer the non-clear class to preserve terrain/features.
    if best_label == 0:
        non_clear_best_label = max((1, 2), key=lambda k: candidate_scores[k])
        non_clear_best_score = candidate_scores[non_clear_best_label]
        if (non_clear_best_score + 0.06) >= best_score:
            best_label = non_clear_best_label
            best_score = non_clear_best_score
    
    return best_label, best_score


def classify_tile(tile_crop, templates, min_confidence=0.45):
    """
    Classify a tile using hybrid approach: template matching + brightness heuristics.
    
    Templates alone fail due to visual style mismatch between Luna and templates.
    This combines:
    1. Template matching scores for each label
    2. Brightness analysis (distinct patterns for clear, green, dirt, chest)
    3. Contrast analysis (textured tiles vs. uniform space)
    """
    h, w = tile_crop.shape[:2]
    
    # Method 1: Template matching
    label_scores = {label: -1.0 for label in templates.keys()}
    tile_crop_norm = _normalize_gray(tile_crop)

    for label, template_list in templates.items():
        for template in template_list:
            resized_template = cv2.resize(template, (w, h), interpolation=cv2.INTER_AREA)
            resized_template_norm = _normalize_gray(resized_template)
            res = cv2.matchTemplate(tile_crop_norm, resized_template_norm, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, _ = cv2.minMaxLoc(res)

            if max_val > label_scores[label]:
                label_scores[label] = max_val
    
    # Method 2: Brightness-based heuristics (calibrated from Luna tile analysis)
    # Actual Luna brightness patterns:
    # - Clear (0): mean 94-120, LOW range 103-125
    # - Green (1): mean 113-175, HIGH/WIDE range (87-217)
    # - Dirt (2): mean 128-167, MEDIUM-HIGH range
    # - Chest (C): mean ~86, MODERATE range ~117
    mean_brightness = float(tile_crop.mean())
    brightness_range = float(tile_crop.max() - tile_crop.min())
    
    brightness_bonus = {0: 0.0, 1: 0.0, 2: 0.0, "C": 0.0}
    
    # Darkest tiles (mean < 90): likely chest (C)
    if mean_brightness < 90:
        brightness_bonus["C"] += 0.25
    
    # Very low brightness with low range (< 100 mean, < 130 range): clear (0)
    if mean_brightness < 100 and brightness_range < 130:
        brightness_bonus[0] += 0.30
    elif mean_brightness < 105 and brightness_range < 140:
        brightness_bonus[0] += 0.20
    
    # Dark chest-like (80-95 mean): boost chest
    if 80 <= mean_brightness < 95:
        brightness_bonus["C"] += 0.20
        brightness_bonus[0] -= 0.10  # Reduce clear likelihood
    
    # Mid-range (100-145): likely green or dirt
    if 100 <= mean_brightness <= 145:
        # LOW range (< 110): more likely clear
        if brightness_range < 110:
            brightness_bonus[0] += 0.15
        # MEDIUM range: could be green
        elif brightness_range < 160:
            brightness_bonus[1] += 0.15
        # HIGH range (> 160): likely green (textured)
        else:
            brightness_bonus[1] += 0.25
    
    # Higher brightness (145-180): likely dirt or green
    if 145 <= mean_brightness <= 180:
        # MEDIUM range: likely dirt
        if brightness_range < 175:
            brightness_bonus[2] += 0.15
        # HIGH range: likely green (with texture)
        else:
            brightness_bonus[1] += 0.20
    
    # Very high brightness (> 180): could be bright green or clear
    if mean_brightness > 180:
        if brightness_range > 150:
            brightness_bonus[1] += 0.15  # Textured green
        else:
            brightness_bonus[0] += 0.20  # Uniform clear
    
    # Apply bonuses to scores
    boosted_scores = {}
    for label in label_scores:
        boosted_scores[label] = label_scores[label] + brightness_bonus.get(label, 0.0)
    
    # Check non-clear labels first (prioritize actual features over empty space)
    non_clear_labels = [label for label in [1, 2, "C"] if label in boosted_scores]
    for label in non_clear_labels:
        if boosted_scores[label] > min_confidence:
            return label, boosted_scores[label]
    
    # If no non-clear label exceeds threshold, check clear
    if boosted_scores.get(0, -1) > (min_confidence * 0.7):  # Slightly lower threshold for clear
        return 0, boosted_scores[0]
    
    # Fallback: return best overall score
    best_label = max(boosted_scores, key=lambda k: boosted_scores[k])
    return best_label, boosted_scores[best_label]


def digitize_image_snippet(image_path, templates, min_confidence=0.45, debug_scores=False):
    gray_img = _to_gray(image_path)
    img_height, img_width = gray_img.shape

    tile_height = img_height // ROWS
    approx_cols = max(1, round(img_width / tile_height))
    tile_width = img_width // approx_cols
    
    # Also load color image for color-based classification hints
    try:
        bgr_img = _to_bgr(image_path)
    except:
        bgr_img = None

    snippet_matrix = []
    snippet_scores = []
    for r in range(ROWS):
        row_data = []
        score_data = []
        for c in range(approx_cols):
            y1, y2 = r * tile_height, (r + 1) * tile_height
            x1, x2 = c * tile_width, (c + 1) * tile_width
            tile_crop = gray_img[y1:y2, x1:x2]
            tile_crop_bgr = bgr_img[y1:y2, x1:x2] if bgr_img is not None else None
            label, score = classify_tile_hybrid(
                tile_crop,
                templates,
                min_confidence=min_confidence,
                tile_crop_bgr=tile_crop_bgr,
            )
            row_data.append(label)
            score_data.append(round(float(score), 4))
        snippet_matrix.append(row_data)
        snippet_scores.append(score_data)

    return snippet_matrix, snippet_scores


def build_global_map(
    html_path,
    images_dir,
    template_dir,
    output_json,
    max_columns,
    debug=False,
    debug_file=None,
    min_confidence=0.45,
    debug_scores=False,
):
    templates = load_templates(template_dir)
    ordered_images = parse_image_order_from_html(html_path, images_dir)

    if not ordered_images:
        raise RuntimeError("No snippet images found.")

    global_map = [[] for _ in range(ROWS)]
    debug_records = []

    for i, image_path in enumerate(ordered_images, start=1):
        if len(global_map[0]) >= max_columns:
            break

        print(f"[{i}/{len(ordered_images)}] Processing {os.path.basename(image_path)}")
        snippet_matrix, snippet_scores = digitize_image_snippet(
            image_path,
            templates,
            min_confidence=min_confidence,
            debug_scores=debug_scores,
        )

        if debug:
            snippet_cols = len(snippet_matrix[0]) if snippet_matrix else 0
            print(f"  Debug snippet cols={snippet_cols}")
            for row_idx, row in enumerate(snippet_matrix, start=1):
                print(f"  R{row_idx}: {row}")
                if debug_scores:
                    print(f"  S{row_idx}: {snippet_scores[row_idx - 1]}")
            if debug_file:
                debug_records.append(
                    {
                        "image": os.path.basename(image_path),
                        "cols": snippet_cols,
                        "rows": snippet_matrix,
                        "scores": snippet_scores,
                    }
                )

        for r in range(ROWS):
            need = max_columns - len(global_map[r])
            if need > 0:
                global_map[r].extend(snippet_matrix[r][:need])

    if len(global_map[0]) < max_columns:
        print(
            f"Warning: stitched {len(global_map[0])} columns, expected {max_columns}. "
            "Check template quality and snippet set completeness."
        )

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(global_map, f, indent=2)

    if debug and debug_file:
        with open(debug_file, "w", encoding="utf-8") as f:
            json.dump(debug_records, f, indent=2)
        print(f"Debug details written to {debug_file}")

    print(f"Done. Wrote {output_json} with shape 6x{len(global_map[0])}.")


def main():
    parser = argparse.ArgumentParser(
        description="Digitize Luna map snippets into a 6x1000 shovel-cost matrix: 0 (open), 1 (green, 1 shovel), 2 (dirt, 2 shovels), C (chest)."
    )
    parser.add_argument(
        "--html",
        default=os.path.join("luna_map", "Luna Scroll Viewer.html"),
        help="Path to the saved Luna viewer HTML.",
    )
    parser.add_argument(
        "--images-dir",
        default=os.path.join("luna_map", "Luna Scroll Viewer_files"),
        help="Directory containing tile_XXXXX.jpeg snippets.",
    )
    parser.add_argument(
        "--template-dir",
        default=".",
        help="Directory containing template_open/green/dirt/chest.jpg files.",
    )
    parser.add_argument(
        "--output",
        default="map_base.json",
        help="Output JSON file path.",
    )
    parser.add_argument(
        "--max-columns",
        type=int,
        default=DEFAULT_MAX_COLUMNS,
        help="Number of columns to stitch (1000 for one map loop).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print per-image snippet rows during digitization.",
    )
    parser.add_argument(
        "--debug-file",
        default="",
        help="Optional JSON file path for per-image snippet debug output.",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=0.20,
        help="Minimum template-match confidence (0.0-1.0) before defaulting to 0 (open). Default 0.20 is tuned for Luna templates.",
    )
    parser.add_argument(
        "--debug-scores",
        action="store_true",
        help="Print per-tile match scores in debug mode.",
    )
    args = parser.parse_args()

    build_global_map(
        html_path=args.html,
        images_dir=args.images_dir,
        template_dir=args.template_dir,
        output_json=args.output,
        max_columns=args.max_columns,
        debug=args.debug,
        debug_file=args.debug_file or None,
        min_confidence=args.min_confidence,
        debug_scores=args.debug_scores,
    )


if __name__ == "__main__":
    main()