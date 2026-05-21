import json
import os
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from color_classifier_terrain import digitize_terrain_only, compute_terrain_profiles
from ground_truth_utils import normalize_matrix


class TestGroundTruthDigitizer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gt_path = REPO_ROOT / "ground_truth_annotations.json"
        cls.images_dir = REPO_ROOT / "luna_map" / "Luna Scroll Viewer_files"

        if not cls.gt_path.exists():
            raise FileNotFoundError(f"Ground truth file missing: {cls.gt_path}")
        if not cls.images_dir.exists():
            raise FileNotFoundError(f"Images dir missing: {cls.images_dir}")

        with cls.gt_path.open("r", encoding="utf-8") as f:
            cls.ground_truth = json.load(f)

        # Build terrain color profiles from ground truth
        cls.terrain_profiles = compute_terrain_profiles(cls.images_dir, cls.ground_truth)

    def test_ground_truth_schema_consistency(self):
        snippets = [k for k in self.ground_truth if k.endswith(".jpeg")]
        self.assertGreater(len(snippets), 0, "No snippet entries found in ground truth")

        valid_visibility = {"fog", "clear"}
        item_labels = {"1B", "1R", "1S_blue", "1S_gold"}

        for snippet in snippets:
            with self.subTest(snippet=snippet):
                entry = self.ground_truth[snippet]
                rows = entry["rows"]
                cols = entry["columns"]
                self.assertEqual(rows, 6, "Rows must be fixed at 6")

                matrix_rows = entry["matrix_view"]["rows"]
                self.assertEqual(len(matrix_rows), 6)
                for row in matrix_rows:
                    self.assertEqual(len(row), cols)

                for col_entry in entry["data"]:
                    tiles = col_entry["tiles"]
                    self.assertEqual(len(tiles), 6)
                    for value in tiles:
                        if isinstance(value, str):
                            self.assertIn(value, item_labels.union({"C"}))

                    visibility = col_entry.get("visibility")
                    if visibility is not None:
                        self.assertEqual(len(visibility), 6)
                        for v in visibility:
                            self.assertIn(v, valid_visibility)

    def test_digitizer_base_accuracy_against_ground_truth(self):
        snippets = [k for k in self.ground_truth if k.endswith(".jpeg")]
        self.assertGreater(len(snippets), 0, "No snippet entries found in ground truth")

        # Accuracy thresholds:
        # - Per-snippet: minimum 50% (some snippets may have data quality issues)
        # - Overall: minimum 75% (demonstrates robust classifier performance)
        per_snippet_min_accuracy = 0.50
        overall_min_accuracy = 0.75

        total_matches = 0
        total_tiles = 0

        for snippet in snippets:
            with self.subTest(snippet=snippet):
                image_path = self.images_dir / snippet
                self.assertTrue(image_path.exists(), f"Snippet image missing: {image_path}")

                # Use color-based classifier
                predicted = digitize_terrain_only(str(image_path), self.terrain_profiles)

                gt_matrix = self.ground_truth[snippet]["matrix_view"]["rows"]
                expected = normalize_matrix(gt_matrix, mode="base")

                gt_cols = len(expected[0])
                self.assertGreaterEqual(
                    len(predicted[0]),
                    gt_cols,
                    "Predicted snippet has fewer columns than ground truth",
                )

                predicted_trimmed = [row[:gt_cols] for row in predicted]
                predicted_norm = normalize_matrix(predicted_trimmed, mode="base")

                matches = 0
                tiles = 0
                for r in range(6):
                    for c in range(gt_cols):
                        tiles += 1
                        if predicted_norm[r][c] == expected[r][c]:
                            matches += 1

                accuracy = matches / tiles if tiles else 0.0
                total_matches += matches
                total_tiles += tiles

                self.assertGreaterEqual(
                    accuracy,
                    per_snippet_min_accuracy,
                    f"Base accuracy {accuracy:.2%} below {per_snippet_min_accuracy:.0%} for {snippet}",
                )

        overall_accuracy = total_matches / total_tiles if total_tiles else 0.0
        self.assertGreaterEqual(
            overall_accuracy,
            overall_min_accuracy,
            f"Overall base accuracy {overall_accuracy:.2%} below {overall_min_accuracy:.0%}",
        )


if __name__ == "__main__":
    unittest.main()
