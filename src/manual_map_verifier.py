"""Interactive GUI for manual snippet-by-snippet map verification.

This tool shows each original snippet image beside an editable digital tile grid.
Click tiles to correct labels, then save and move to the next snippet.
"""

from __future__ import annotations

import argparse
import base64
import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2

from color_classifier_items import (
    classify_tile_with_items,
    extract_item_profiles_from_templates,
    extract_terrain_profiles_from_templates,
)
from color_classifier_terrain import compute_terrain_profiles
from digitise_luna_map_html import parse_image_order_from_html

try:
    import tkinter as tk
    from tkinter import messagebox, ttk
except ImportError as exc:  # pragma: no cover
    raise RuntimeError("tkinter is required for the manual verifier GUI") from exc


ROWS = 6
DEFAULT_LABEL_ORDER = [0, 1, 2, "C", "1B", "1R", "1S_blue", "1S_gold"]
LABEL_COLORS = {
    0: "#e8f7f2",
    1: "#93cf7b",
    2: "#b98a57",
    "C": "#f0bd52",
    "1B": "#ff8080",
    "1R": "#6e7fbf",
    "1S_blue": "#78b9f3",
    "1S_gold": "#f4d35e",
}
LABEL_DESCRIPTIONS = {
    0: "Clear / Open terrain",
    1: "Grass terrain",
    2: "Dirt terrain",
    "C": "Chest tile",
    "1B": "Grass item: Bomb",
    "1R": "Grass item: Rocket",
    "1S_blue": "Grass item: Blue Star",
    "1S_gold": "Grass item: Gold Star",
}


@dataclass
class SnippetSlice:
    image_path: Path
    start_col: int
    cols: int

    @property
    def end_col(self) -> int:
        return self.start_col + self.cols


def _normalize_label(value: Any) -> Any:
    if isinstance(value, str):
        value = value.strip()
        if value in {"0", "1", "2"}:
            return int(value)
    return value


def _iter_labels(matrix: Iterable[Iterable[Any]]) -> list[Any]:
    labels = []
    seen = set()
    for row in matrix:
        for cell in row:
            cell = _normalize_label(cell)
            if cell not in seen:
                seen.add(cell)
                labels.append(cell)
    return labels


def load_map_json(path: Path) -> tuple[dict[str, Any] | None, list[list[Any]]]:
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)

    if isinstance(payload, dict) and "map" in payload:
        matrix = payload["map"]
        return payload, matrix
    if isinstance(payload, list):
        return None, payload
    raise ValueError("Map JSON must be either a list of rows or an object with key 'map'.")


def validate_matrix(matrix: list[list[Any]]) -> int:
    if len(matrix) != ROWS:
        raise ValueError(f"Expected {ROWS} rows, found {len(matrix)}")
    widths = {len(row) for row in matrix}
    if len(widths) != 1:
        raise ValueError("All map rows must have identical width")
    width = next(iter(widths), 0)
    if width <= 0:
        raise ValueError("Map must contain at least one column")
    return width


def compute_counts(matrix: list[list[Any]]) -> tuple[dict[str, int], dict[str, int]]:
    terrain = {"0": 0, "1": 0, "2": 0, "C": 0}
    items = {"1B": 0, "1R": 0, "1S_blue": 0, "1S_gold": 0}

    for row in matrix:
        for cell in row:
            norm = _normalize_label(cell)
            if norm in (0, 1, 2):
                terrain[str(norm)] += 1
            elif norm == "C":
                terrain["C"] += 1
            elif norm in items:
                items[norm] += 1

    return terrain, items


def estimate_snippet_cols(image_path: Path) -> int:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Failed to load snippet image: {image_path}")

    height, width = img.shape[:2]
    tile_height = max(1, height // ROWS)
    approx_cols = max(1, round(width / tile_height))
    return approx_cols


def build_snippet_slices(
    html_path: Path,
    images_dir: Path,
    total_columns: int,
    max_snippets: int | None = None,
) -> list[SnippetSlice]:
    ordered = parse_image_order_from_html(str(html_path), str(images_dir))
    if not ordered:
        raise RuntimeError("No snippet images found in HTML ordering")

    slices: list[SnippetSlice] = []
    start = 0
    for idx, image in enumerate(ordered):
        if max_snippets is not None and idx >= max_snippets:
            break
        if start >= total_columns:
            break

        path = Path(image)
        cols = estimate_snippet_cols(path)
        cols = min(cols, total_columns - start)
        if cols <= 0:
            break

        slices.append(SnippetSlice(image_path=path, start_col=start, cols=cols))
        start += cols

    if not slices:
        raise RuntimeError("Unable to map snippets onto the digitized map columns")
    if start < total_columns:
        raise RuntimeError(
            f"Snippet coverage only reached {start}/{total_columns} columns. "
            "Check HTML/images inputs for ordering mismatch."
        )

    return slices


class ManualMapVerifier(tk.Tk):
    def __init__(
        self,
        map_path: Path,
        output_path: Path,
        payload: dict[str, Any] | None,
        matrix: list[list[Any]],
        snippet_slices: list[SnippetSlice],
        labels: list[Any],
        tile_size: int,
        start_index: int,
        template_dir: Path | None,
        ground_truth_path: Path | None,
        verified_dir: Path,
    ) -> None:
        super().__init__()
        self.title("Luna Map Manual Verifier")
        self.geometry("1450x820")

        self.map_path = map_path
        self.output_path = output_path
        self.payload = payload
        self.matrix = matrix
        self.snippet_slices = snippet_slices
        self.labels = labels
        self.tile_size = max(18, tile_size)
        self.tile_size_var = tk.IntVar(value=self.tile_size)
        self.template_dir = template_dir
        self.ground_truth_path = ground_truth_path
        self.verified_dir = verified_dir
        self.verified_dir.mkdir(parents=True, exist_ok=True)
        self.images_dir = self.snippet_slices[0].image_path.parent if self.snippet_slices else None

        self.current_idx = max(0, min(start_index, len(self.snippet_slices) - 1))
        self.active_label = tk.StringVar(value=str(self.labels[0]))
        self.jump_var = tk.StringVar(value=str(self.current_idx + 1))
        self.status_var = tk.StringVar(value="Ready")
        self.classifier_ready = False
        self.terrain_profiles: dict[Any, Any] = {}
        self.item_profiles: dict[Any, Any] = {}
        self.terrain_template_profiles: dict[Any, Any] = {}
        self.tuning_vars: dict[str, tk.DoubleVar] = {}
        self.rerun_status_var = tk.StringVar(value="Rerun status: idle")
        self.rerun_progress_var = tk.IntVar(value=0)
        self.rerun_busy = False
        self.hover_debug_var = tk.StringVar(value="Hover Debug: move mouse over a grid tile")
        self.last_hover_cell: tuple[int, int] | None = None

        self._cached_snip_path: Path | None = None
        self._cached_snip_bgr: Any = None
        self._cached_tile_height = 0
        self._cached_tile_width = 0
        self._cached_cols = 0

        self._left_image_ref: tk.PhotoImage | None = None
        self._dirty = False
        self.verified_indices = self._load_verified_indices()
        self._apply_verified_truth_overrides()

        self._ui_ready = True  # Set ready before building UI to allow early callbacks
        self._build_ui()
        self._init_classifier_context()
        self._bind_shortcuts()
        self.refresh_view()

    def _build_ui(self) -> None:
        toolbar = ttk.Frame(self)
        toolbar.pack(fill="x", padx=8, pady=8)

        ttk.Button(toolbar, text="Prev", command=self.prev_snippet).pack(side="left")
        ttk.Button(toolbar, text="Next", command=self.next_snippet).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="Save", command=self.save_map).pack(side="left", padx=(14, 0))
        ttk.Button(toolbar, text="Save + Next", command=self.save_and_next).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="Save Truth", command=self.save_truth_current_snippet).pack(side="left", padx=(6, 0))
        ttk.Button(toolbar, text="Next Unverified", command=self.next_unverified_snippet).pack(side="left", padx=(6, 0))

        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Label(toolbar, text="Jump:").pack(side="left", padx=(0, 4))
        jump_entry = ttk.Entry(toolbar, textvariable=self.jump_var, width=7)
        jump_entry.pack(side="left")
        jump_entry.bind("<Return>", lambda _e: self.jump_to_snippet())
        ttk.Button(toolbar, text="Go", command=self.jump_to_snippet).pack(side="left", padx=(6, 0))

        ttk.Separator(toolbar, orient="vertical").pack(side="left", fill="y", padx=10)
        ttk.Button(toolbar, text="Zoom -", command=self.zoom_out).pack(side="left")
        ttk.Button(toolbar, text="Zoom +", command=self.zoom_in).pack(side="left", padx=(6, 0))
        ttk.Label(toolbar, text="Tile Px:").pack(side="left", padx=(10, 4))
        tile_spin = ttk.Spinbox(
            toolbar,
            from_=18,
            to=180,
            increment=2,
            width=5,
            textvariable=self.tile_size_var,
            command=self.apply_tile_size_from_spinbox,
        )
        tile_spin.pack(side="left")
        tile_spin.bind("<Return>", lambda _e: self.apply_tile_size_from_spinbox())

        ttk.Label(toolbar, text="Paint Label:").pack(side="left", padx=(18, 6))
        label_box = ttk.Combobox(
            toolbar,
            textvariable=self.active_label,
            values=[str(x) for x in self.labels],
            width=12,
            state="readonly",
        )
        label_box.pack(side="left")

        self.info_label = ttk.Label(toolbar, text="")
        self.info_label.pack(side="left", padx=(18, 0))

        tuning = ttk.Labelframe(self, text="Classification Tuning")
        tuning.pack(fill="x", padx=8, pady=(0, 6))

        slider_specs = [
            ("blue_ratio_min", "Blue Min", 0.02, 0.35, 0.120),
            ("gold_ratio_min", "Gold Min", 0.02, 0.35, 0.120),
            ("red_ratio_min", "Red Min", 0.02, 0.30, 0.090),
            ("sat_ratio_min", "Sat Min", 0.05, 0.35, 0.140),
            ("terrain_item_margin", "Terrain Margin", 0.00, 0.25, 0.070),
            ("item_separation_margin", "Item Gap", 0.00, 0.20, 0.050),
        ]

        for idx, (key, label, low, high, default) in enumerate(slider_specs):
            var = tk.DoubleVar(value=default)
            self.tuning_vars[key] = var
            row = idx // 3
            col = (idx % 3) * 3

            ttk.Label(tuning, text=label).grid(row=row, column=col, sticky="w", padx=(8, 4), pady=4)
            scale = tk.Scale(
                tuning,
                from_=low,
                to=high,
                orient="horizontal",
                resolution=0.005,
                length=180,
                variable=var,
                showvalue=False,
                command=self.on_slider_changed,
            )
            scale.grid(row=row, column=col + 1, sticky="w", pady=2)
            ttk.Label(tuning, textvariable=var, width=6).grid(row=row, column=col + 2, sticky="w", padx=(4, 10))

        buttons = ttk.Frame(tuning)
        buttons.grid(row=2, column=0, columnspan=9, sticky="w", padx=8, pady=(4, 8))
        self.reclassify_current_btn = ttk.Button(
            buttons,
            text="Rerun Current Snippet",
            command=self.reclassify_current_snippet,
        )
        self.reclassify_current_btn.pack(side="left")
        self.reclassify_all_btn = ttk.Button(
            buttons,
            text="Rerun All Snippets",
            command=self.reclassify_all_snippets,
        )
        self.reclassify_all_btn.pack(side="left", padx=(6, 0))

        rerun_panel = ttk.Frame(tuning)
        rerun_panel.grid(row=3, column=0, columnspan=9, sticky="we", padx=8, pady=(0, 8))
        ttk.Label(rerun_panel, textvariable=self.rerun_status_var).pack(anchor="w")
        self.rerun_progress = ttk.Progressbar(
            rerun_panel,
            orient="horizontal",
            mode="determinate",
            variable=self.rerun_progress_var,
            maximum=100,
            length=420,
        )
        self.rerun_progress.pack(anchor="w", pady=(4, 0))
        ttk.Label(rerun_panel, textvariable=self.hover_debug_var, wraplength=1280).pack(anchor="w", pady=(6, 0))

        panes = ttk.Panedwindow(self, orient="horizontal")
        panes.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        left_frame = ttk.Labelframe(panes, text="Original Snippet")
        right_frame = ttk.Labelframe(panes, text="Editable Digital Grid")

        panes.add(left_frame, weight=1)
        panes.add(right_frame, weight=1)

        self.left_canvas = tk.Canvas(left_frame, background="#111", highlightthickness=0)
        self.left_canvas.pack(fill="both", expand=True, padx=6, pady=6)

        self.right_canvas = tk.Canvas(right_frame, background="#222", highlightthickness=0)
        self.right_canvas.pack(fill="both", expand=True, padx=6, pady=6)
        self.right_canvas.bind("<Button-1>", self.on_grid_left_click)
        self.right_canvas.bind("<Button-3>", self.on_grid_right_click)
        self.right_canvas.bind("<Motion>", self.on_grid_hover)
        self.right_canvas.bind("<Leave>", self.on_grid_leave)

        bottom = ttk.Frame(self)
        bottom.pack(fill="both", padx=8, pady=(0, 8))

        ttk.Label(bottom, text="Current snippet rows (JSON preview):").pack(anchor="w")
        self.preview_text = tk.Text(bottom, height=8, wrap="none")
        self.preview_text.pack(fill="both", expand=True)


        legend = ttk.Labelframe(bottom, text="Legend")
        legend.pack(fill="x", pady=(8, 0))
        self._build_legend(legend)

        status = ttk.Label(self, textvariable=self.status_var, anchor="w")
        status.pack(fill="x", padx=8, pady=(0, 8))

    def _build_legend(self, parent: ttk.Labelframe) -> None:
        for idx, label in enumerate(self.labels):
            color = LABEL_COLORS.get(label, "#cccccc")
            desc = LABEL_DESCRIPTIONS.get(label, "Custom / Unknown label")

            col = idx % 4
            row = idx // 4
            cell = ttk.Frame(parent)
            cell.grid(row=row, column=col, sticky="w", padx=(8, 14), pady=4)

            swatch = tk.Canvas(cell, width=14, height=14, highlightthickness=1, highlightbackground="#333")
            swatch.create_rectangle(0, 0, 14, 14, fill=color, outline=color)
            swatch.pack(side="left", padx=(0, 6))

            text = f"{label}: {desc}"
            ttk.Label(cell, text=text).pack(side="left")

    def _bind_shortcuts(self) -> None:
        self.bind("<Control-s>", lambda _e: self.save_map())
        self.bind("<Return>", lambda _e: self.save_and_next())
        self.bind("<Left>", lambda _e: self.prev_snippet())
        self.bind("<Right>", lambda _e: self.next_snippet())
        self.bind("<plus>", lambda _e: self.zoom_in())
        self.bind("<minus>", lambda _e: self.zoom_out())
        self.bind("<KeyPress-equal>", lambda _e: self.zoom_in())

    def _init_classifier_context(self) -> None:
        if self.template_dir is None or self.images_dir is None or self.ground_truth_path is None:
            self.status_var.set("Reclassify disabled: template dir or ground truth not provided")
            self.reclassify_current_btn.config(state="disabled")
            self.reclassify_all_btn.config(state="disabled")
            return

        if not self.template_dir.exists() or not self.ground_truth_path.exists():
            self.status_var.set("Reclassify disabled: template dir or ground truth path missing")
            self.reclassify_current_btn.config(state="disabled")
            self.reclassify_all_btn.config(state="disabled")
            return

        try:
            with self.ground_truth_path.open("r", encoding="utf-8") as f:
                gt_data = json.load(f)

            self.terrain_profiles = compute_terrain_profiles(self.images_dir, gt_data)
            self.item_profiles = extract_item_profiles_from_templates(self.template_dir)
            self.terrain_template_profiles = extract_terrain_profiles_from_templates(self.template_dir)
            self.classifier_ready = True
            self.status_var.set("Classifier loaded. Tune sliders and rerun snippet or all.")
        except Exception as exc:
            self.classifier_ready = False
            self.reclassify_current_btn.config(state="disabled")
            self.reclassify_all_btn.config(state="disabled")
            self.status_var.set(f"Reclassify disabled: {exc}")

    def _get_tuning(self) -> dict[str, float]:
        return {k: float(v.get()) for k, v in self.tuning_vars.items()}

    def on_slider_changed(self, _value: str | None = None) -> None:
        if self.last_hover_cell is None:
            return
        row, col = self.last_hover_cell
        self._update_hover_debug(row, col)

    def _ensure_snippet_cache(self, snip: SnippetSlice) -> bool:
        if self._cached_snip_path == snip.image_path and self._cached_snip_bgr is not None:
            return True

        img = cv2.imread(str(snip.image_path))
        if img is None:
            self._cached_snip_path = None
            self._cached_snip_bgr = None
            return False

        img_height, img_width = img.shape[:2]
        tile_height = img_height // ROWS
        approx_cols = max(1, round(img_width / tile_height))
        tile_width = img_width // approx_cols

        self._cached_snip_path = snip.image_path
        self._cached_snip_bgr = img
        self._cached_tile_height = tile_height
        self._cached_tile_width = tile_width
        self._cached_cols = approx_cols
        return True

    def _get_cached_tile_bgr(self, snip: SnippetSlice, row: int, col: int):
        if not self._ensure_snippet_cache(snip):
            return None

        if row < 0 or row >= ROWS:
            return None
        if col < 0 or col >= min(snip.cols, self._cached_cols):
            return None

        y1, y2 = row * self._cached_tile_height, (row + 1) * self._cached_tile_height
        x1, x2 = col * self._cached_tile_width, (col + 1) * self._cached_tile_width
        return self._cached_snip_bgr[y1:y2, x1:x2]

    def _update_hover_debug(self, row: int, col: int) -> None:
        snip = self.current_slice()
        map_val = self.matrix[row][snip.start_col + col]

        if not self.classifier_ready:
            self.hover_debug_var.set(
                f"Hover Debug: r{row} c{col} | map={map_val} | classifier unavailable"
            )
            return

        tile_bgr = self._get_cached_tile_bgr(snip, row, col)
        if tile_bgr is None:
            self.hover_debug_var.set(f"Hover Debug: r{row} c{col} | map={map_val} | tile unavailable")
            return

        tuning = self._get_tuning()
        pred, dbg = classify_tile_with_items(
            tile_bgr,
            self.terrain_profiles,
            self.item_profiles,
            terrain_template_profiles=self.terrain_template_profiles,
            tuning=tuning,
            return_debug=True,
        )

        ratios = dbg.get("color_ratios", {})
        t = dbg.get("tuning", {})
        decision = dbg.get("decision", "-")
        best_t = dbg.get("best_terrain", "-")
        best_ts = dbg.get("best_terrain_score", 0.0)
        item_scores = dbg.get("item_scores", {})
        if item_scores:
            top_item = min(item_scores, key=item_scores.get)
            top_item_score = item_scores[top_item]
            item_text = f" topItem={top_item}:{top_item_score:.3f}"
        else:
            item_text = ""

        self.hover_debug_var.set(
            "Hover Debug: "
            f"r{row} c{col} map={map_val} pred={pred} via={decision} | "
            f"blue {ratios.get('blue', 0.0):.3f}/{t.get('blue_ratio_min', 0.0):.3f}, "
            f"gold {ratios.get('gold', 0.0):.3f}/{t.get('gold_ratio_min', 0.0):.3f}, "
            f"red {ratios.get('red', 0.0):.3f}/{t.get('red_ratio_min', 0.0):.3f}, "
            f"sat {ratios.get('saturated', 0.0):.3f}/{t.get('sat_ratio_min', 0.0):.3f} | "
            f"terrain={best_t}:{float(best_ts):.3f}{item_text}"
        )

    def _set_rerun_busy(self, busy: bool) -> None:
        self.rerun_busy = busy
        state = "disabled" if busy else "normal"
        self.reclassify_current_btn.config(state=state if self.classifier_ready else "disabled")
        self.reclassify_all_btn.config(state=state if self.classifier_ready else "disabled")

    def _mark_rerun_complete(self, scope: str, changed_tiles: int, total_units: int) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        self.rerun_status_var.set(
            f"Rerun complete ({scope}) at {ts}: changed {changed_tiles} tiles across {total_units}."
        )
        self.rerun_progress_var.set(100)

    def _classify_snippet_slice(self, snip: SnippetSlice, tuning: dict[str, float]) -> int:
        img = cv2.imread(str(snip.image_path))
        if img is None:
            raise FileNotFoundError(f"Failed to load: {snip.image_path}")

        img_height, img_width = img.shape[:2]
        tile_height = img_height // ROWS
        approx_cols = max(1, round(img_width / tile_height))
        tile_width = img_width // approx_cols
        cols = min(snip.cols, approx_cols)
        changed = 0

        for r in range(ROWS):
            for c in range(cols):
                y1, y2 = r * tile_height, (r + 1) * tile_height
                x1, x2 = c * tile_width, (c + 1) * tile_width
                tile_bgr = img[y1:y2, x1:x2]
                label = classify_tile_with_items(
                    tile_bgr,
                    self.terrain_profiles,
                    self.item_profiles,
                    terrain_template_profiles=self.terrain_template_profiles,
                    tuning=tuning,
                )
                target_col = snip.start_col + c
                old = self.matrix[r][target_col]
                if old != label:
                    changed += 1
                self.matrix[r][target_col] = label

        self._dirty = True
        return changed

    def reclassify_current_snippet(self) -> None:
        if not self.classifier_ready:
            messagebox.showerror("Classifier Unavailable", "Reclassification context is not ready.")
            return

        snip = self.current_slice()
        tuning = self._get_tuning()
        self._set_rerun_busy(True)
        self.rerun_progress_var.set(0)
        self.rerun_status_var.set("Running rerun for current snippet...")
        self.update_idletasks()

        changed = self._classify_snippet_slice(snip, tuning)
        self._mark_rerun_complete("current snippet", changed, 1)
        self._set_rerun_busy(False)
        self.status_var.set(
            f"Reclassified current snippet with tuning: blue={tuning['blue_ratio_min']:.3f}, "
            f"gold={tuning['gold_ratio_min']:.3f}, red={tuning['red_ratio_min']:.3f}"
        )
        self.refresh_view()

    def reclassify_all_snippets(self) -> None:
        if not self.classifier_ready:
            messagebox.showerror("Classifier Unavailable", "Reclassification context is not ready.")
            return

        if not messagebox.askyesno("Rerun All", "Reclassify all snippets with current slider settings?"):
            return

        tuning = self._get_tuning()
        total = len(self.snippet_slices)
        changed_total = 0
        self._set_rerun_busy(True)
        self.rerun_progress.configure(maximum=total)
        self.rerun_progress_var.set(0)
        self.rerun_status_var.set(f"Running rerun for all snippets... 0/{total}")
        self.update_idletasks()

        for idx, snip in enumerate(self.snippet_slices, start=1):
            changed_total += self._classify_snippet_slice(snip, tuning)
            self.rerun_progress_var.set(idx)
            self.rerun_status_var.set(f"Running rerun for all snippets... {idx}/{total}")
            if idx % 10 == 0 or idx == total:
                self.status_var.set(f"Reclassifying all snippets... {idx}/{total}")
            self.update_idletasks()

        self.status_var.set(
            f"Reclassified all snippets ({total}) with current tuning. Save to persist results."
        )
        self._mark_rerun_complete("all snippets", changed_total, total)
        self._set_rerun_busy(False)
        self.refresh_view()

    def current_slice(self) -> SnippetSlice:
        return self.snippet_slices[self.current_idx]

    def _verified_truth_path(self, idx: int) -> Path:
        return self.verified_dir / f"snippet_{idx + 1:04d}.json"

    def _write_truth_file_for_index(self, idx: int) -> Path:
        snip = self.snippet_slices[idx]
        snippet_rows = [row[snip.start_col : snip.end_col] for row in self.matrix]
        payload = {
            "snippet_index": idx,
            "snippet_number": idx + 1,
            "image_name": snip.image_path.name,
            "image_path": str(snip.image_path),
            "columns": {
                "start": snip.start_col,
                "end": snip.end_col - 1,
                "count": snip.cols,
            },
            "rows": snippet_rows,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        out_path = self._verified_truth_path(idx)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return out_path

    def _load_verified_indices(self) -> set[int]:
        indices: set[int] = set()
        total = len(self.snippet_slices)
        for p in self.verified_dir.glob("snippet_*.json"):
            m = re.match(r"snippet_(\d+)\.json$", p.name)
            if not m:
                continue
            idx = int(m.group(1)) - 1
            if 0 <= idx < total:
                indices.add(idx)
        return indices

    def _apply_verified_truth_overrides(self) -> None:
        """Load saved snippet truth files and apply them to the current matrix.

        This preserves manual snippet edits across restarts even when --map-json
        points to a non-updated source map.
        """
        for idx in sorted(self.verified_indices):
            path = self._verified_truth_path(idx)
            if not path.exists():
                continue
            try:
                with path.open("r", encoding="utf-8") as f:
                    payload = json.load(f)
                rows = payload.get("rows")
                if not isinstance(rows, list) or len(rows) != ROWS:
                    continue

                snip = self.snippet_slices[idx]
                if any(not isinstance(r, list) for r in rows):
                    continue
                if any(len(r) < snip.cols for r in rows):
                    continue

                for r in range(ROWS):
                    for c in range(snip.cols):
                        self.matrix[r][snip.start_col + c] = _normalize_label(rows[r][c])
            except Exception:
                # Keep startup resilient if an individual truth file is malformed.
                continue

    def save_truth_current_snippet(self) -> None:
        out_path = self._write_truth_file_for_index(self.current_idx)
        self.verified_indices.add(self.current_idx)
        self.status_var.set(f"Saved truth for snippet {self.current_idx + 1} to {out_path}")
        self.refresh_view()

    def next_unverified_snippet(self) -> None:
        total = len(self.snippet_slices)
        if len(self.verified_indices) >= total:
            self.status_var.set("All snippets are verified.")
            return

        for idx in range(self.current_idx + 1, total):
            if idx not in self.verified_indices:
                self.current_idx = idx
                self.refresh_view()
                return

        for idx in range(0, self.current_idx + 1):
            if idx not in self.verified_indices:
                self.current_idx = idx
                self.refresh_view()
                return

    def jump_to_snippet(self) -> None:
        raw = self.jump_var.get().strip()
        if not raw:
            return
        try:
            requested = int(raw)
        except ValueError:
            self.status_var.set(f"Invalid snippet number: {raw}")
            return

        max_snip = len(self.snippet_slices)
        if requested < 1 or requested > max_snip:
            self.status_var.set(f"Snippet must be in range 1..{max_snip}")
            return

        self.current_idx = requested - 1
        self.refresh_view()

    def snippet_matrix(self) -> list[list[Any]]:
        snip = self.current_slice()
        return [row[snip.start_col : snip.end_col] for row in self.matrix]

    def refresh_view(self) -> None:
        if not getattr(self, '_ui_ready', False):
            # UI not ready, skip rendering
            return
        snip = self.current_slice()
        total = len(self.snippet_slices)
        self._ensure_snippet_cache(snip)
        if not hasattr(self, "left_canvas") or self.left_canvas is None:
            print("[ERROR] left_canvas not initialized before refresh_view call.")
            return
        self.info_label.config(
            text=(
                f"Snippet {self.current_idx + 1}/{total} "
                f"{'[VERIFIED]' if self.current_idx in self.verified_indices else '[UNVERIFIED]'} | "
                f"{snip.image_path.name} | Cols {snip.start_col}-{snip.end_col - 1} ({snip.cols}) | "
                f"Verified {len(self.verified_indices)}/{total}"
            )
        )
        self.jump_var.set(str(self.current_idx + 1))

        self._render_left_image(snip)
        self._render_grid(snip)
        self._update_preview()
        self.last_hover_cell = None
        self.hover_debug_var.set("Hover Debug: move mouse over a grid tile")

    def _render_left_image(self, snip: SnippetSlice) -> None:
        if not hasattr(self, "left_canvas") or self.left_canvas is None:
            print("[ERROR] left_canvas not initialized before _render_left_image call.")
            return
        if not self._ensure_snippet_cache(snip):
            self.left_canvas.delete("all")
            self.left_canvas.create_text(20, 20, text="Image load failed", anchor="nw", fill="#fff")
            return
        bgr = self._cached_snip_bgr

        target_w = snip.cols * self.tile_size
        target_h = ROWS * self.tile_size
        interpolation = cv2.INTER_NEAREST if self.tile_size >= 36 else cv2.INTER_AREA
        resized = cv2.resize(bgr, (target_w, target_h), interpolation=interpolation)

        ok, png_buf = cv2.imencode(".png", resized)
        if not ok:
            self.left_canvas.delete("all")
            self.left_canvas.create_text(20, 20, text="Image encode failed", anchor="nw", fill="#fff")
            return

        encoded = base64.b64encode(png_buf.tobytes()).decode("ascii")
        self._left_image_ref = tk.PhotoImage(data=encoded)

        self.left_canvas.config(width=target_w, height=target_h)
        self.left_canvas.delete("all")
        self.left_canvas.create_image(0, 0, anchor="nw", image=self._left_image_ref)

    def _render_grid(self, snip: SnippetSlice) -> None:
        self.right_canvas.delete("all")

        width = snip.cols * self.tile_size
        height = ROWS * self.tile_size
        self.right_canvas.config(width=width, height=height)

        for r in range(ROWS):
            for c in range(snip.cols):
                value = _normalize_label(self.matrix[r][snip.start_col + c])
                x1 = c * self.tile_size
                y1 = r * self.tile_size
                x2 = x1 + self.tile_size
                y2 = y1 + self.tile_size

                fill = LABEL_COLORS.get(value, "#cccccc")
                self.right_canvas.create_rectangle(x1, y1, x2, y2, fill=fill, outline="#1b1b1b", width=1)
                self.right_canvas.create_text(
                    x1 + self.tile_size // 2,
                    y1 + self.tile_size // 2,
                    text=str(value),
                    fill="#111",
                    font=("Consolas", max(9, self.tile_size // 3), "bold"),
                )

    def _set_tile_value(self, row: int, col: int, value: Any) -> None:
        snip = self.current_slice()
        global_col = snip.start_col + col
        self.matrix[row][global_col] = value
        self._dirty = True

    def _set_tile_size(self, value: int) -> None:
        self.tile_size = max(18, min(180, int(value)))
        self.tile_size_var.set(self.tile_size)
        self.refresh_view()

    def apply_tile_size_from_spinbox(self) -> None:
        try:
            value = int(self.tile_size_var.get())
        except (TypeError, ValueError):
            value = self.tile_size
        self._set_tile_size(value)

    def zoom_in(self) -> None:
        self._set_tile_size(self.tile_size + 6)

    def zoom_out(self) -> None:
        self._set_tile_size(self.tile_size - 6)

    def _label_from_active(self) -> Any:
        return _normalize_label(self.active_label.get())

    def on_grid_left_click(self, event: tk.Event) -> None:
        snip = self.current_slice()
        col = event.x // self.tile_size
        row = event.y // self.tile_size
        if row < 0 or row >= ROWS or col < 0 or col >= snip.cols:
            return

        current = _normalize_label(self.matrix[row][snip.start_col + col])
        if current not in self.labels:
            current = self.labels[0]

        idx = self.labels.index(current)
        prev_value = self.labels[(idx - 1) % len(self.labels)]
        self._set_tile_value(row, col, prev_value)
        self.active_label.set(str(prev_value))
        self._render_grid(snip)
        self._update_preview()
        self._update_hover_debug(row, col)

    def on_grid_right_click(self, event: tk.Event) -> None:
        snip = self.current_slice()
        col = event.x // self.tile_size
        row = event.y // self.tile_size
        if row < 0 or row >= ROWS or col < 0 or col >= snip.cols:
            return

        current = _normalize_label(self.matrix[row][snip.start_col + col])
        if current not in self.labels:
            current = self.labels[0]

        idx = self.labels.index(current)
        next_value = self.labels[(idx + 1) % len(self.labels)]
        self._set_tile_value(row, col, next_value)
        self.active_label.set(str(next_value))
        self._render_grid(snip)
        self._update_preview()
        self._update_hover_debug(row, col)

    def on_grid_hover(self, event: tk.Event) -> None:
        snip = self.current_slice()
        col = event.x // self.tile_size
        row = event.y // self.tile_size
        if row < 0 or row >= ROWS or col < 0 or col >= snip.cols:
            return
        self.last_hover_cell = (row, col)
        self._update_hover_debug(row, col)

    def on_grid_leave(self, _event: tk.Event) -> None:
        self.last_hover_cell = None
        self.hover_debug_var.set("Hover Debug: move mouse over a grid tile")

    def _update_preview(self) -> None:
        data = self.snippet_matrix()
        pretty = json.dumps(data, indent=2)
        self.preview_text.delete("1.0", "end")
        self.preview_text.insert("1.0", pretty)

    def prev_snippet(self) -> None:
        if self.current_idx <= 0:
            return
        self.current_idx -= 1
        self.refresh_view()

    def next_snippet(self) -> None:
        if self.current_idx >= len(self.snippet_slices) - 1:
            return
        self.current_idx += 1
        self.refresh_view()

    def _build_output_payload(self) -> Any:
        if self.payload is None:
            return self.matrix

        out = dict(self.payload)
        out["map"] = self.matrix
        out["dimensions"] = {
            "rows": ROWS,
            "columns": len(self.matrix[0]),
        }
        terrain_counts, item_counts = compute_counts(self.matrix)
        out["terrain_counts"] = terrain_counts
        out["item_counts"] = item_counts
        return out

    def save_map(self) -> None:
        output = self._build_output_payload()
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with self.output_path.open("w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)

        # Saving the map also marks this snippet as verified and writes per-snippet truth.
        truth_path = self._write_truth_file_for_index(self.current_idx)
        self.verified_indices.add(self.current_idx)
        self._dirty = False
        self.status_var.set(
            f"Saved to: {self.output_path} | Marked snippet {self.current_idx + 1} verified ({truth_path.name})"
        )
        self.refresh_view()

    def save_and_next(self) -> None:
        self.save_map()
        if self.current_idx < len(self.snippet_slices) - 1:
            self.current_idx += 1
            self.refresh_view()


def parse_label_order(order: str | None, matrix: list[list[Any]]) -> list[Any]:
    if order:
        parsed = [_normalize_label(x.strip()) for x in order.split(",") if x.strip()]
    else:
        parsed = []

    labels = list(parsed)
    for label in DEFAULT_LABEL_ORDER:
        if label not in labels:
            labels.append(label)

    for discovered in _iter_labels(matrix):
        if discovered not in labels:
            labels.append(discovered)

    return labels


def main() -> int:
    parser = argparse.ArgumentParser(description="Manual verifier for digitized Luna map snippets")
    parser.add_argument("--map-json", required=True, help="Digitized map JSON to edit")
    parser.add_argument("--html", required=True, help="Path to Luna Scroll Viewer HTML")
    parser.add_argument("--images-dir", required=True, help="Path to snippet image directory")
    parser.add_argument(
        "--output",
        default="map_manual_verified.json",
        help="Where corrected map JSON should be written",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=42,
        help="Pixel size of each digital tile in the editable grid",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Snippet index to open first (0-based)",
    )
    parser.add_argument(
        "--max-snippets",
        type=int,
        default=None,
        help="Optional cap for snippet coverage when debugging",
    )
    parser.add_argument(
        "--label-order",
        default=None,
        help="Comma-separated label order for paint/cycle controls",
    )
    parser.add_argument(
        "--template-dir",
        default="luna_map/tile_templates",
        help="Template directory used for classifier-driven reruns",
    )
    parser.add_argument(
        "--ground-truth",
        default="ground_truth_annotations.json",
        help="Ground-truth JSON used to build terrain profiles for reruns",
    )
    parser.add_argument(
        "--verified-dir",
        default="verified_snippets_truth",
        help="Folder for per-snippet verified truth JSON files",
    )

    args = parser.parse_args()

    map_path = Path(args.map_json)
    output_path = Path(args.output)
    html_path = Path(args.html)
    images_dir = Path(args.images_dir)

    payload, matrix = load_map_json(map_path)
    total_columns = validate_matrix(matrix)
    labels = parse_label_order(args.label_order, matrix)

    snippet_slices = build_snippet_slices(
        html_path=html_path,
        images_dir=images_dir,
        total_columns=total_columns,
        max_snippets=args.max_snippets,
    )

    app = ManualMapVerifier(
        map_path=map_path,
        output_path=output_path,
        payload=payload,
        matrix=matrix,
        snippet_slices=snippet_slices,
        labels=labels,
        tile_size=args.tile_size,
        start_index=args.start_index,
        template_dir=Path(args.template_dir),
        ground_truth_path=Path(args.ground_truth),
        verified_dir=Path(args.verified_dir),
    )
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
