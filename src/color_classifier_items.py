"""
Enhanced color classifier with item detection.
Extends terrain classification to detect items on grass tiles.
"""

import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from color_classifier_terrain import (
    extract_tile_color_stats,
    terrain_color_distance,
    compute_terrain_profiles,
)


TEMPLATE_PROFILE_FILE = "color_template_histograms.json"
ITEM_LABELS = ["1B", "1R", "1S_blue", "1S_gold"]
TERRAIN_LABELS = [0, 1, 2, "C"]
ITEM_SCORE_THRESHOLDS = {
    "1B": 0.34,
    "1R": 0.42,
    "1S_blue": 0.42,
    "1S_gold": 0.42,
}
DEFAULT_TUNING = {
    "blue_ratio_min": 0.120,
    "gold_ratio_min": 0.120,
    "red_ratio_min": 0.090,
    "sat_ratio_min": 0.140,
    "terrain_item_margin": 0.07,
    "item_separation_margin": 0.05,
}


def _tuning_value(tuning: dict[str, float] | None, key: str) -> float:
    if tuning and key in tuning:
        return float(tuning[key])
    return float(DEFAULT_TUNING[key])


def _normalize_label(value: str | int) -> str | int:
    if isinstance(value, str) and value in {"0", "1", "2"}:
        return int(value)
    return value


def _label_to_key(label: str | int) -> str:
    return str(label)


def _key_to_label(key: str) -> str | int:
    if key in {"0", "1", "2"}:
        return int(key)
    return key


def _template_file_to_label(filename: str) -> str | int | None:
    name = filename.lower()

    if "with_bomb" in name or "bomb" in name:
        return "1B"
    if "with_rocket" in name or "rocket" in name:
        return "1R"
    if "with_blue_star" in name or "blue_star" in name:
        return "1S_blue"
    if "with_gold_star" in name or "gold_star" in name:
        return "1S_gold"

    if "chest" in name:
        return "C"
    if "clear" in name or "open" in name:
        return 0
    if "green" in name:
        return 1
    if "dirt" in name:
        return 2
    return None


def _extract_hsv_histogram(tile_bgr: np.ndarray, bins: int = 16) -> np.ndarray:
    hsv = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1, 2], None, [bins, bins, bins], [0, 180, 0, 256, 0, 256])
    hist = cv2.normalize(hist, None, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
    return hist.flatten().astype(np.float32)


def build_template_color_profiles(template_dir: Path | str, output_path: Path | str | None = None) -> dict[str, Any]:
    """Build color stats + HSV histogram profiles from template images."""
    template_path = Path(template_dir)
    grouped: dict[str, list[dict[str, Any]]] = {}

    valid_ext = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
    for file_path in sorted(template_path.iterdir()):
        if file_path.suffix.lower() not in valid_ext:
            continue

        label = _template_file_to_label(file_path.name)
        if label is None:
            continue

        img = cv2.imread(str(file_path))
        if img is None:
            continue

        label_key = _label_to_key(_normalize_label(label))
        stats = extract_tile_color_stats(img)
        hist = _extract_hsv_histogram(img)

        grouped.setdefault(label_key, []).append(
            {
                "filename": file_path.name,
                "stats": stats,
                "hist": hist.tolist(),
            }
        )

    profiles: dict[str, Any] = {
        "meta": {
            "histogram_space": "HSV",
            "histogram_bins": [16, 16, 16],
            "source_dir": str(template_path),
        },
        "profiles": {},
    }

    for label_key, entries in grouped.items():
        stats_list = [x["stats"] for x in entries]
        avg_stats = {
            "b_mean": float(np.mean([s["b_mean"] for s in stats_list])),
            "g_mean": float(np.mean([s["g_mean"] for s in stats_list])),
            "r_mean": float(np.mean([s["r_mean"] for s in stats_list])),
            "brightness": float(np.mean([s["brightness"] for s in stats_list])),
            "g_r_diff": float(np.mean([s["g_r_diff"] for s in stats_list])),
        }

        avg_hist = np.mean(np.array([x["hist"] for x in entries], dtype=np.float32), axis=0)
        if avg_hist.sum() > 0:
            avg_hist = avg_hist / avg_hist.sum()

        profiles["profiles"][label_key] = {
            "count": len(entries),
            "stats": avg_stats,
            "avg_hist": avg_hist.tolist(),
            "variants": entries,
        }

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", encoding="utf-8") as f:
            json.dump(profiles, f, indent=2)

    return profiles


def load_template_color_profiles(profile_path: Path | str) -> dict[str, Any]:
    with Path(profile_path).open("r", encoding="utf-8") as f:
        return json.load(f)


def get_or_create_template_color_profiles(template_dir: Path | str) -> dict[str, Any]:
    template_path = Path(template_dir)
    profile_path = template_path / TEMPLATE_PROFILE_FILE
    if profile_path.exists():
        return load_template_color_profiles(profile_path)
    return build_template_color_profiles(template_path, profile_path)


def extract_item_profiles_from_templates(template_dir):
    """
    Extract item profiles from persisted template color profile file.
    """
    item_profiles = {}
    profile_data = get_or_create_template_color_profiles(template_dir)
    prof = profile_data.get("profiles", {})
    for item_label in ITEM_LABELS:
        key = _label_to_key(item_label)
        if key in prof:
            item_profiles[item_label] = prof[key]

    return item_profiles


def extract_terrain_profiles_from_templates(template_dir):
    """Extract terrain/chest profiles from persisted template color profile file."""
    terrain_profiles = {}
    profile_data = get_or_create_template_color_profiles(template_dir)
    prof = profile_data.get("profiles", {})
    for terrain_label in TERRAIN_LABELS:
        key = _label_to_key(terrain_label)
        if key in prof:
            terrain_profiles[terrain_label] = prof[key]
    return terrain_profiles


def item_color_distance(tile_stats, profile):
    """Distance metric for item matching from channel stats."""
    if "stats" in profile:
        profile = profile["stats"]

    # Items have more variation, so use looser weighting
    g_r_diff = (tile_stats["g_r_diff"] - profile["g_r_diff"]) / 18.0
    r_diff = (tile_stats["r_mean"] - profile["r_mean"]) / 50.0
    g_diff = (tile_stats["g_mean"] - profile["g_mean"]) / 50.0
    b_diff = (tile_stats["b_mean"] - profile["b_mean"]) / 50.0

    dist = 3.0 * g_r_diff**2 + 0.6 * (r_diff**2 + g_diff**2 + b_diff**2)
    return np.sqrt(max(0, dist))


def _histogram_distance(tile_hist: np.ndarray, profile_entry: dict[str, Any]) -> float:
    """Return best histogram distance against all template variants for a label."""
    distances = []

    variants = profile_entry.get("variants", []) if isinstance(profile_entry, dict) else []
    if variants:
        for variant in variants:
            variant_hist = np.array(variant["hist"], dtype=np.float32)
            corr = cv2.compareHist(tile_hist, variant_hist, cv2.HISTCMP_CORREL)
            distances.append((1.0 - corr) / 2.0)
    elif isinstance(profile_entry, dict) and "avg_hist" in profile_entry:
        avg_hist = np.array(profile_entry["avg_hist"], dtype=np.float32)
        corr = cv2.compareHist(tile_hist, avg_hist, cv2.HISTCMP_CORREL)
        distances.append((1.0 - corr) / 2.0)

    if not distances:
        return 1.0
    return float(min(distances))


def _extract_color_presence_ratios(tile_bgr: np.ndarray) -> dict[str, float]:
    """Measure how much key item/chest colors are present in a tile."""
    hsv = cv2.cvtColor(tile_bgr, cv2.COLOR_BGR2HSV)

    # Blue shapes (blue star and chest accents)
    blue_mask = cv2.inRange(hsv, np.array([88, 70, 60], dtype=np.uint8), np.array([138, 255, 255], dtype=np.uint8))

    # Gold/yellow shape (gold star)
    gold_mask = cv2.inRange(hsv, np.array([16, 95, 95], dtype=np.uint8), np.array([42, 255, 255], dtype=np.uint8))

    # Red shape (bomb fuse/markings or rocket)
    red_low = cv2.inRange(hsv, np.array([0, 85, 70], dtype=np.uint8), np.array([12, 255, 255], dtype=np.uint8))
    red_high = cv2.inRange(hsv, np.array([165, 85, 70], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))
    red_mask = cv2.bitwise_or(red_low, red_high)

    # Saturated pixels are useful for filtering flat grass/background.
    sat_mask = cv2.inRange(hsv, np.array([0, 85, 0], dtype=np.uint8), np.array([179, 255, 255], dtype=np.uint8))

    # Remove tiny speckles so neighboring-tile bleed is less likely to trigger hard rules.
    kernel = np.ones((3, 3), dtype=np.uint8)
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_OPEN, kernel)
    gold_mask = cv2.morphologyEx(gold_mask, cv2.MORPH_OPEN, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

    total = float(tile_bgr.shape[0] * tile_bgr.shape[1])
    if total <= 0:
        return {
            "blue": 0.0,
            "gold": 0.0,
            "red": 0.0,
            "saturated": 0.0,
            "blue_center": 0.0,
            "gold_center": 0.0,
            "red_center": 0.0,
            "blue_component": 0.0,
            "red_component": 0.0,
        }

    h, w = hsv.shape[:2]
    cy1, cy2 = int(0.15 * h), int(0.85 * h)
    cx1, cx2 = int(0.15 * w), int(0.85 * w)
    center_area = float(max(1, (cy2 - cy1) * (cx2 - cx1)))

    blue_center = float(cv2.countNonZero(blue_mask[cy1:cy2, cx1:cx2]) / center_area)
    gold_center = float(cv2.countNonZero(gold_mask[cy1:cy2, cx1:cx2]) / center_area)
    red_center = float(cv2.countNonZero(red_mask[cy1:cy2, cx1:cx2]) / center_area)

    def _largest_component_ratio(mask: np.ndarray) -> float:
        n, _labels, stats, _centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return 0.0
        max_area = float(max(stats[i, cv2.CC_STAT_AREA] for i in range(1, n)))
        return max_area / total

    blue_component = _largest_component_ratio(blue_mask)
    red_component = _largest_component_ratio(red_mask)

    return {
        "blue": float(cv2.countNonZero(blue_mask) / total),
        "gold": float(cv2.countNonZero(gold_mask) / total),
        "red": float(cv2.countNonZero(red_mask) / total),
        "saturated": float(cv2.countNonZero(sat_mask) / total),
        "blue_center": blue_center,
        "gold_center": gold_center,
        "red_center": red_center,
        "blue_component": blue_component,
        "red_component": red_component,
    }


def classify_tile_with_items(
    tile_bgr,
    terrain_profiles,
    item_profiles,
    terrain_template_profiles=None,
    tuning: dict[str, float] | None = None,
    return_debug: bool = False,
):
    """
    Classify tile with terrain and item detection.
    Returns label: 0, 1, 2, 1B, 1R, 1S_blue, 1S_gold, C
    """
    tile_stats = extract_tile_color_stats(tile_bgr)
    debug: dict[str, Any] = {}

    def _emit(label):
        if return_debug:
            debug["label"] = label
            return label, debug
        return label
    blue_ratio_min = _tuning_value(tuning, "blue_ratio_min")
    gold_ratio_min = _tuning_value(tuning, "gold_ratio_min")
    red_ratio_min = _tuning_value(tuning, "red_ratio_min")
    sat_ratio_min = _tuning_value(tuning, "sat_ratio_min")
    terrain_item_margin = _tuning_value(tuning, "terrain_item_margin")
    item_separation_margin = _tuning_value(tuning, "item_separation_margin")
    # Make blue slider materially affect blue-star acceptance.
    blue_hist_max = max(0.24, min(0.40, 0.38 - 0.35 * blue_ratio_min))
    blue_item_score_threshold = max(0.34, min(0.55, 0.52 - 0.45 * blue_ratio_min))
    forced_red_bomb_min = 0.031
    forced_blue_star_min = 0.100
    forced_blue_presence_min = 0.012
    debug["tuning"] = {
        "blue_ratio_min": blue_ratio_min,
        "gold_ratio_min": gold_ratio_min,
        "red_ratio_min": red_ratio_min,
        "sat_ratio_min": sat_ratio_min,
        "terrain_item_margin": terrain_item_margin,
        "item_separation_margin": item_separation_margin,
        "blue_hist_max": blue_hist_max,
        "blue_item_score_threshold": blue_item_score_threshold,
        "forced_red_bomb_min": forced_red_bomb_min,
        "forced_blue_star_min": forced_blue_star_min,
        "forced_blue_presence_min": forced_blue_presence_min,
    }

    # First: classify terrain
    terrain_scores = {}
    for label in [0, 1, 2]:
        if label in terrain_profiles:
            terrain_scores[label] = terrain_color_distance(tile_stats, terrain_profiles[label])

    best_terrain = min(terrain_scores, key=terrain_scores.get)
    best_terrain_score = terrain_scores[best_terrain]

    # Fallback heuristic for ambiguous terrain
    second_best_terrain = min((k for k in terrain_scores if k != best_terrain), key=terrain_scores.get)
    second_best_score = terrain_scores[second_best_terrain]

    if (
        best_terrain_score > 0
        and abs(best_terrain_score - second_best_score) < 0.1 * max(best_terrain_score, 0.1)
    ):
        brightness = tile_stats["brightness"]
        if brightness < 105:
            best_terrain = 0
        elif brightness > 155:
            best_terrain = 2
        else:
            best_terrain = 1

    # Blend with template-derived terrain histogram profile when available.
    tile_hist = _extract_hsv_histogram(tile_bgr)
    color_ratios = _extract_color_presence_ratios(tile_bgr)
    if terrain_template_profiles:
        for label in [0, 1, 2]:
            profile_entry = terrain_template_profiles.get(label)
            if profile_entry is None:
                profile_entry = terrain_template_profiles.get(str(label))
            if profile_entry is None or label not in terrain_scores:
                continue
            hist_dist = _histogram_distance(tile_hist, profile_entry)
            terrain_scores[label] = 0.65 * terrain_scores[label] + 0.35 * hist_dist

        best_terrain = min(terrain_scores, key=terrain_scores.get)
        best_terrain_score = terrain_scores[best_terrain]
    debug["terrain_scores"] = {str(k): float(v) for k, v in terrain_scores.items()}
    debug["best_terrain"] = best_terrain
    debug["best_terrain_score"] = float(best_terrain_score)

    grass_like = False
    if 1 in terrain_scores:
        grass_like = (best_terrain == 1) or (terrain_scores[1] <= (best_terrain_score + 0.08))
    debug["grass_like"] = bool(grass_like)

    # Optional chest signal (chests can contain blue but usually less than blue stars).
    chest_hist_dist = 1.0
    grass_hist_dist = 1.0
    clear_hist_dist = 1.0
    dirt_hist_dist = 1.0
    if terrain_template_profiles:
        chest_profile = terrain_template_profiles.get("C")
        if chest_profile is not None:
            chest_hist_dist = _histogram_distance(tile_hist, chest_profile)
        grass_profile = terrain_template_profiles.get(1)
        if grass_profile is None:
            grass_profile = terrain_template_profiles.get("1")
        if grass_profile is not None:
            grass_hist_dist = _histogram_distance(tile_hist, grass_profile)
        clear_profile = terrain_template_profiles.get(0)
        if clear_profile is None:
            clear_profile = terrain_template_profiles.get("0")
        if clear_profile is not None:
            clear_hist_dist = _histogram_distance(tile_hist, clear_profile)
        dirt_profile = terrain_template_profiles.get(2)
        if dirt_profile is None:
            dirt_profile = terrain_template_profiles.get("2")
        if dirt_profile is not None:
            dirt_hist_dist = _histogram_distance(tile_hist, dirt_profile)
    debug["terrain_hist_dist"] = {
        "grass": float(grass_hist_dist),
        "clear": float(clear_hist_dist),
        "dirt": float(dirt_hist_dist),
        "chest": float(chest_hist_dist),
    }
    debug["color_ratios"] = {k: float(v) for k, v in color_ratios.items()}

    # User-requested hard rules:
    # 1) Any meaningful red (>=0.031) must be bomb.
    red_signal = max(color_ratios.get("red_center", 0.0), color_ratios.get("red_component", 0.0))
    blue_signal = max(color_ratios.get("blue_center", 0.0), color_ratios.get("blue_component", 0.0))
    debug["forced_signals"] = {"red_signal": float(red_signal), "blue_signal": float(blue_signal)}

    if red_signal >= forced_red_bomb_min:
        debug["decision"] = "forced red->bomb"
        return _emit("1B")

    # 2) Any blue presence must map to either blue star or chest.
    #    Blue >=0.100 is treated as blue star by default.
    if blue_signal >= forced_blue_presence_min:
        if blue_signal >= forced_blue_star_min:
            debug["decision"] = "forced blue>=0.100->blue_star"
            return _emit("1S_blue")

        blue_profile = item_profiles.get("1S_blue") if item_profiles else None
        if blue_profile is not None:
            blue_hist_dist = _histogram_distance(tile_hist, blue_profile)
            if chest_hist_dist <= (blue_hist_dist + 0.015):
                debug["decision"] = "forced blue->chest"
                return _emit("C")

        debug["decision"] = "forced blue->blue_star"
        return _emit("1S_blue")

    # Hard color cues first, as requested.
    # Strong blue -> likely blue star unless chest profile is clearly better.
    if (
        grass_like
        and item_profiles.get("1S_blue") is not None
        and color_ratios["blue"] >= blue_ratio_min
        and color_ratios["saturated"] >= sat_ratio_min
    ):
        blue_hist_dist = _histogram_distance(tile_hist, item_profiles["1S_blue"])
        if blue_hist_dist < blue_hist_max:
            if chest_hist_dist < 0.28 and color_ratios["blue"] < 0.150 and chest_hist_dist + 0.02 < blue_hist_dist:
                debug["decision"] = "chest over blue"
                return _emit("C")
            if (
                blue_hist_dist + 0.06 < grass_hist_dist
                and blue_hist_dist + 0.04 < clear_hist_dist
                and blue_hist_dist + 0.04 < dirt_hist_dist
            ):
                debug["decision"] = "blue hard-cue"
                return _emit("1S_blue")

    # Strong gold/yellow -> gold star
    if (
        grass_like
        and item_profiles.get("1S_gold") is not None
        and color_ratios["gold"] >= gold_ratio_min
        and color_ratios["saturated"] >= sat_ratio_min
    ):
        gold_hist_dist = _histogram_distance(tile_hist, item_profiles["1S_gold"])
        if gold_hist_dist < 0.34:
            if (
                color_ratios["blue"] < 0.070
                and gold_hist_dist + 0.07 < grass_hist_dist
                and gold_hist_dist + 0.07 < dirt_hist_dist
                and gold_hist_dist + 0.05 < clear_hist_dist
            ):
                debug["decision"] = "gold hard-cue"
                return _emit("1S_gold")

    # Strong red -> bomb or rocket, choose whichever template is closer.
    if grass_like and color_ratios["red"] >= red_ratio_min and color_ratios["saturated"] >= sat_ratio_min:
        red_candidates = {}
        if item_profiles.get("1B") is not None:
            red_candidates["1B"] = _histogram_distance(tile_hist, item_profiles["1B"])
        if item_profiles.get("1R") is not None:
            red_candidates["1R"] = _histogram_distance(tile_hist, item_profiles["1R"])

        if red_candidates:
            best_red_item = min(red_candidates, key=red_candidates.get)
            best_red_dist = red_candidates[best_red_item]
            if best_red_dist < 0.34:
                if len(red_candidates) == 1:
                    if best_red_dist + terrain_item_margin < grass_hist_dist:
                        debug["decision"] = "red hard-cue"
                        return _emit(best_red_item)
                other_label = "1R" if best_red_item == "1B" else "1B"
                other_dist = red_candidates[other_label]
                if (
                    (other_dist - best_red_dist) >= item_separation_margin
                    and best_red_dist + terrain_item_margin < grass_hist_dist
                ):
                    debug["decision"] = "red hard-cue"
                    return _emit(best_red_item)

    # Chest fallback: moderate blue and chest profile clearly closer.
    if 0 in terrain_scores and chest_hist_dist < 0.26 and 0.065 <= color_ratios["blue"] <= 0.150:
        clear_score = terrain_scores.get(0, 1.0)
        if clear_score <= (best_terrain_score + 0.10):
            debug["decision"] = "chest fallback"
            return _emit("C")

    # Second: if terrain is grass (1), check for items.
    # Use both stats and histogram matching and require margin to avoid bomb over-calls.
    if best_terrain == 1 and item_profiles:
        item_scores = {}
        item_hist_scores = {}
        for item_label in ITEM_LABELS:
            if item_label in item_profiles:
                stats_dist = item_color_distance(tile_stats, item_profiles[item_label])
                hist_dist = _histogram_distance(tile_hist, item_profiles[item_label])
                item_hist_scores[item_label] = hist_dist
                item_scores[item_label] = 0.45 * stats_dist + 0.55 * hist_dist

        if item_scores:
            best_item = min(item_scores, key=item_scores.get)
            best_item_score = item_scores[best_item]
            debug["item_scores"] = {k: float(v) for k, v in item_scores.items()}

            if len(item_scores) > 1:
                second_best = min(v for k, v in item_scores.items() if k != best_item)
            else:
                second_best = 1.0

            score_threshold = ITEM_SCORE_THRESHOLDS.get(best_item, 0.42)
            if best_item == "1S_blue":
                score_threshold = min(score_threshold, blue_item_score_threshold)
            pass_score = best_item_score < score_threshold
            pass_margin = (second_best - best_item_score) >= item_separation_margin
            pass_terrain = best_item_score < (best_terrain_score - 0.03)

            pass_bomb_guard = True
            if best_item == "1B":
                grass_profile = None
                if terrain_template_profiles:
                    grass_profile = terrain_template_profiles.get(1)
                    if grass_profile is None:
                        grass_profile = terrain_template_profiles.get("1")

                if grass_profile is not None:
                    grass_hist_dist = _histogram_distance(tile_hist, grass_profile)
                    # Bomb should be clearly closer to bomb template than plain grass.
                    pass_bomb_guard = (item_hist_scores["1B"] + terrain_item_margin) < grass_hist_dist

            if (
                pass_score
                and pass_margin
                and pass_terrain
                and pass_bomb_guard
            ):
                debug["decision"] = "item fallback"
                return _emit(best_item)

    debug["decision"] = "terrain fallback"
    return _emit(best_terrain)


def digitize_with_items(image_path, terrain_profiles, item_profiles):
    """
    Digitize image into 6×N grid with terrain and item detection.
    """
    ROWS = 6

    try:
        bgr_img = cv2.imread(str(image_path))
        if bgr_img is None:
            raise ValueError(f"Failed to load image: {image_path}")

        img_height, img_width = bgr_img.shape[:2]

        # Calculate tile dimensions
        tile_height = img_height // ROWS
        approx_cols = max(1, round(img_width / tile_height))
        tile_width = img_width // approx_cols

        # Digitize
        snippet_matrix = []
        for r in range(ROWS):
            row_data = []
            for c in range(approx_cols):
                y1, y2 = r * tile_height, (r + 1) * tile_height
                x1, x2 = c * tile_width, (c + 1) * tile_width
                tile_bgr = bgr_img[y1:y2, x1:x2]

                label = classify_tile_with_items(tile_bgr, terrain_profiles, item_profiles)
                row_data.append(label)

            snippet_matrix.append(row_data)

        return snippet_matrix

    except Exception as e:
        print(f"Error digitizing {image_path}: {e}")
        return None


if __name__ == "__main__":
    # Test: extract profiles from templates and persist histogram file
    template_dir = Path(__file__).parent.parent / "luna_map" / "tile_templates"
    profile_file = template_dir / TEMPLATE_PROFILE_FILE
    profiles = build_template_color_profiles(template_dir, profile_file)
    item_profiles = extract_item_profiles_from_templates(template_dir)

    print(f"Saved template color profiles: {profile_file}")
    print(f"Labels captured: {sorted(profiles.get('profiles', {}).keys())}")
    print("Item Profiles:")
    for label, profile in item_profiles.items():
        stats = profile.get("stats", profile)
        print(
            f"  {label}: B={stats['b_mean']:.1f}, G={stats['g_mean']:.1f}, "
            f"R={stats['r_mean']:.1f}, brightness={stats['brightness']:.1f}, "
            f"G-R={stats['g_r_diff']:.1f}"
        )
