# Luna Map Digitizer

A Python utility to convert Luna Scroll Viewer HTML snapshots into deterministic 6×1000 tile matrices for the Treasure Dig Event game.

## Overview

The digitizer processes a collection of image snippets (tiles) captured from a Luna map viewer, classifies each tile into one of four shovel-cost categories, and stitches them into a single deterministic game map.

### Tile Classifications
- **0** – Open/Cleared (requires 0 shovels, empty space)
- **1** – Green (requires 1 shovel to clear)  
- **2** – Dirt (requires 2 shovels to clear)
- **C** – Chest (requires 0 shovels, treasure loot)

## Requirements

- Python 3.7+
- OpenCV (`cv2`): `pip install opencv-python`

## Installation

1. Place this script in the `src/` directory alongside your Luna snippets and templates.
2. Install dependencies:
   ```bash
   pip install opencv-python
   ```

## Usage

### Basic Command

```bash
python src/digitise_luna_map_html.py \
  --html "luna_map/Luna Scroll Viewer.html" \
  --images-dir "luna_map/Luna Scroll Viewer_files" \
  --template-dir "luna_map/tile_templates" \
  --output "map_base_preview.json"
```

### Command-Line Arguments

#### Required Arguments
- `--html PATH`  
  Path to the saved Luna Scroll Viewer HTML file (contains image stitching order).

- `--images-dir PATH`  
  Directory containing snippet image files (e.g., `tile_00000.jpeg`, `tile_00001.jpeg`, etc.).

- `--template-dir PATH`  
  Directory containing tile template images for classification. Supports:
  - Keywords in filenames: `clear`, `open`, `green`, `dirt`, `chest`
  - Variants: `bright_*.PNG`, `dim_*.PNG`

- `--output PATH`  
  Output JSON file path (e.g., `map_base_preview.json`).

#### Optional Arguments

- `--max-columns INT` (default: 1000)  
  Maximum number of columns to include in output map. Useful for testing with smaller subsets.  
  Example: `--max-columns 120` generates a 6×120 preview.

- `--min-confidence FLOAT` (default: 0.20)  
  Confidence threshold (0.0–1.0) for tile classification. Lower values accept weaker matches but may increase false positives.  
  - Recommended: `0.20` (default, well-tuned for Luna templates)
  - For stricter matching: `0.25` or higher
  - For looser matching: `0.15` or lower

- `--debug`  
  Print per-image row classifications and confidence scores to stdout.

- `--debug-scores`  
  Include confidence scores in debug output (only used with `--debug`).

- `--debug-file PATH`  
  Write detailed per-image classification records to a JSON file. Useful for analysis and tuning.  
  Each record contains: `image`, `cols`, `rows`, and `scores`.

### Example Commands

#### Full Production Run
Generate a complete 6×1000 map at optimal confidence:
```bash
python src/digitise_luna_map_html.py \
  --html "luna_map/Luna Scroll Viewer.html" \
  --images-dir "luna_map/Luna Scroll Viewer_files" \
  --template-dir "luna_map/tile_templates" \
  --output "map_base_preview.json" \
  --max-columns 1000 \
  --min-confidence 0.20
```

#### Preview with Debug Output
Generate a small preview (120 columns) with detailed debugging:
```bash
python src/digitise_luna_map_html.py \
  --html "luna_map/Luna Scroll Viewer.html" \
  --images-dir "luna_map/Luna Scroll Viewer_files" \
  --template-dir "luna_map/tile_templates" \
  --output "map_preview.json" \
  --max-columns 120 \
  --debug \
  --debug-scores
```

#### Confidence Tuning
Test with a different confidence threshold and save debug records:
```bash
python src/digitise_luna_map_html.py \
  --html "luna_map/Luna Scroll Viewer.html" \
  --images-dir "luna_map/Luna Scroll Viewer_files" \
  --template-dir "luna_map/tile_templates" \
  --output "map_test.json" \
  --max-columns 500 \
  --min-confidence 0.25 \
  --debug-file "debug_records.json"
```

#### Conservative Classification (Higher Threshold)
Reduce false positives by increasing confidence threshold:
```bash
python src/digitise_luna_map_html.py \
  --html "luna_map/Luna Scroll Viewer.html" \
  --images-dir "luna_map/Luna Scroll Viewer_files" \
  --template-dir "luna_map/tile_templates" \
  --output "map_conservative.json" \
  --min-confidence 0.30
```

#### Aggressive Classification (Lower Threshold)
Detect more features by lowering confidence threshold:
```bash
python src/digitise_luna_map_html.py \
  --html "luna_map/Luna Scroll Viewer.html" \
  --images-dir "luna_map/Luna Scroll Viewer_files" \
  --template-dir "luna_map/tile_templates" \
  --output "map_aggressive.json" \
  --min-confidence 0.15
```

## Manual Verification GUI

Use the GUI verifier to inspect each snippet side-by-side against its digitized columns, click tiles to correct labels, then save and move forward.

### Launch

```bash
python src/manual_map_verifier.py \
  --map-json "map_final_with_items.json" \
  --html "luna_map/Luna Scroll Viewer.html" \
  --images-dir "luna_map/Luna Scroll Viewer_files" \
  --output "map_manual_verified.json"
```

### What You See

- Left panel: original snippet image.
- Right panel: editable digital tile grid for exactly the same snippet columns.
- Bottom panel: JSON preview of the current snippet's 6xN rows.
- Legend panel: color chips plus shorthand-to-meaning mapping (terrain and item labels).
- Classification Tuning panel: sliders for color/margin thresholds with snippet/all rerun actions.
- Hover Debug line: live per-tile diagnostics (ratios, thresholds, terrain/item score hints, and decision path).

### Editing Workflow

- Choose `Paint Label` (for example `0`, `1`, `2`, `C`, `1B`, `1R`, `1S_blue`, `1S_gold`).
- Left-click a tile in the digital grid to apply the selected label.
- Right-click a tile to cycle to the next label quickly.
- Use `Zoom +`, `Zoom -`, or `Tile Px` to enlarge/shrink both the snippet image and the grid together.
- Adjust tuning sliders (`Blue Min`, `Gold Min`, `Red Min`, `Sat Min`, `Terrain Margin`, `Item Gap`).
- Click `Rerun Current Snippet` to reclassify only the visible snippet with current slider values.
- Click `Rerun All Snippets` to reclassify the whole map with the same slider values.
- Hover a tile in the editable grid to inspect why that tile is classified the way it is.
- Move sliders while hovering a tile to see diagnostics re-evaluate immediately.
- Click `Save + Next` to write the corrected map and advance snippet-by-snippet.

### Useful Shortcuts

- `Ctrl+S`: save output JSON.
- `Enter`: save and move to next snippet.
- Left/Right arrow keys: previous/next snippet.
- `+`/`=` key: zoom in.
- `-` key: zoom out.

### Optional Arguments

- `--start-index INT`: open at a specific snippet index.
- `--tile-size INT`: change visual tile size in pixels.
- `--max-snippets INT`: limit snippet coverage for quick debugging.
- `--label-order "..."`: custom comma-separated paint/cycle label order.
- `--template-dir PATH`: template folder used by the rerun classifier.
- `--ground-truth PATH`: ground-truth JSON used to build terrain profiles for reruns.

## Output Format

### Main Output (map_base_preview.json)

A 6×1000 JSON array representing the game board:

```json
[
  [0, 1, 0, 2, "C", 1, 0, 0, ...],  // Row 0 (top)
  [1, 1, "C", 0, 0, 1, 2, 0, ...],  // Row 1
  [0, "C", 1, 1, 0, 0, 1, 0, ...],  // Row 2
  [1, 0, 1, 0, "C", 1, 0, 2, ...],  // Row 3
  [0, 1, 0, 1, 1, "C", 0, 0, ...],  // Row 4
  [1, 0, "C", 0, 1, 0, 2, 1, ...]   // Row 5 (bottom)
]
```

- **Shape:** 6 rows × N columns (where N ≤ max-columns)
- **Values:** `0` (0 shovels), `1` (1 shovel), `2` (2 shovels), or `"C"` (chest, 0 shovels)
- **Stitching Order:** Left-to-right, determined by HTML image order

### Debug Output (--debug-file)

JSON array of per-image records:

```json
[
  {
    "image": "tile_00000.jpeg",
    "cols": 8,
    "rows": [[0, 1, 0, 1, 0, ...], [1, 0, 1, 0, 1, ...], ...],
    "scores": [[0.45, 0.52, 0.38, ...], [...], ...]
  },
  ...
]
```

- `image`: Filename of the processed snippet
- `cols`: Number of columns extracted from this image
- `rows`: 6×cols classification matrix
- `scores`: 6×cols confidence score matrix (0.0–1.0)

## Algorithm Details

### Classification Process
1. **Normalize:** Apply histogram equalization to handle bright/dim lighting variations
2. **Template Matching:** Compare tile against each template class using `cv2.TM_CCOEFF_NORMED`
3. **Prioritization:** Check non-clear labels (1, 2, C) first; only default to 0 if all fail to exceed threshold
4. **Scoring:** Return best-matching label and its confidence score

### Template Support
- **Multi-variant templates:** Supports multiple template images per class (e.g., bright/dim variants)
- **Keyword-based loading:** Automatically categorizes templates by filename keywords:
  - `clear`, `open` → 0
  - `green` → 1
  - `dirt` → 2
  - `chest` → C

## Troubleshooting

### "Missing required template files"
**Cause:** Template directory doesn't contain templates for 1 (green), 2 (dirt), or C (chest).  
**Solution:** Ensure template directory has files with keywords: `green`, `dirt`, `chest` in their names.

### All tiles classified as 0 (clear)
**Cause:** Confidence threshold too high or templates don't match snippet tiles well.  
**Solution:** 
- Lower `--min-confidence` to 0.15 or 0.10
- Check template image quality and sizes
- Use `--debug` to inspect scores

### Unexpected high confidence scores for wrong classes
**Cause:** Templates may have lighting, size, or quality differences.  
**Solution:**
- Use `--debug-file` to analyze per-image scores
- Adjust `--min-confidence` based on score distribution
- Consider updating or adding template variants

### Map too sparse (lots of 0s)
**Cause:** Confidence threshold too conservative.  
**Solution:** Try `--min-confidence 0.15` or lower.

### Map too noisy (wrong classifications)
**Cause:** Confidence threshold too aggressive.  
**Solution:** Try `--min-confidence 0.25` or higher, or review template quality.

## Performance

- **Speed:** ~100–200 tiles/second on typical hardware
- **Full run (560 tiles):** ~3–6 seconds
- **Memory:** Minimal; processes one snippet at a time

## Known Limitations

- Assumes input HTML preserves correct stitching order via `<img>` tags
- Requires exact tile dimensions; irregular-sized snippets may reduce accuracy
- Template matching score ranges (0.15–0.75) are hardware/image-dependent

## Future Improvements

- Add ML-based classification option (e.g., CNN)
- Export to alternative formats (CSV, XML, binary)

## Optional Vision Model Experiment

If color-rule classification is unstable, you can test an embedding-based vision approach on GPU:

```bash
pip install torch torchvision
python src/vision_tile_classifier.py \
  --template-dir "luna_map/tile_templates" \
  --snippet "luna_map/Luna Scroll Viewer_files/tile_00022.jpeg" \
  --output "vision_snippet_output.json" \
  --device auto
```

- Uses a pretrained CNN backbone to embed templates and tiles.
- Classifies each tile by nearest template prototype in embedding space.
- Useful as a comparison baseline against color-threshold logic.
