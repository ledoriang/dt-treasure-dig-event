"""Optional vision-model tile classifier using CNN embeddings + template prototypes.

This is an experimental helper for scenarios where rule-based color thresholds are unstable.
It uses a pretrained torchvision backbone and nearest-prototype matching.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROWS = 6


def file_to_label(name: str) -> str | int | None:
    n = name.lower()
    if "with_bomb" in n or "bomb" in n:
        return "1B"
    if "with_rocket" in n or "rocket" in n:
        return "1R"
    if "with_blue_star" in n or "blue_star" in n:
        return "1S_blue"
    if "with_gold_star" in n or "gold_star" in n:
        return "1S_gold"
    if "chest" in n:
        return "C"
    if "clear" in n or "open" in n:
        return 0
    if "green" in n:
        return 1
    if "dirt" in n:
        return 2
    return None


class VisionTemplateClassifier:
    def __init__(self, device: str = "auto") -> None:
        try:
            import torch
            import torchvision.models as models
            import torchvision.transforms as T
        except Exception as exc:
            raise RuntimeError(
                "Vision classifier requires torch + torchvision. "
                "Install with: pip install torch torchvision"
            ) from exc

        self.torch = torch
        self.T = T

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1
        base = models.mobilenet_v3_large(weights=weights)
        self.model = torch.nn.Sequential(*list(base.children())[:-1]).to(self.device).eval()
        self.preprocess = weights.transforms()
        self.prototypes: dict[str, Any] = {}

    def _embed_bgr(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil = self.T.functional.to_pil_image(rgb)
        tensor = self.preprocess(pil).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            feat = self.model(tensor).flatten(1)
            feat = self.torch.nn.functional.normalize(feat, dim=1)
        return feat.squeeze(0).detach().cpu().numpy()

    def fit_from_templates(self, template_dir: Path) -> dict[str, int]:
        grouped: dict[str, list[np.ndarray]] = {}
        for p in sorted(template_dir.iterdir()):
            if p.suffix.lower() not in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                continue
            label = file_to_label(p.name)
            if label is None:
                continue
            img = cv2.imread(str(p))
            if img is None:
                continue
            grouped.setdefault(str(label), []).append(self._embed_bgr(img))

        for label, embeds in grouped.items():
            proto = np.mean(np.stack(embeds, axis=0), axis=0)
            norm = np.linalg.norm(proto) + 1e-9
            self.prototypes[label] = proto / norm

        return {k: len(v) for k, v in grouped.items()}

    def predict_tile(self, tile_bgr: np.ndarray) -> str | int:
        emb = self._embed_bgr(tile_bgr)
        best_label = None
        best_score = -1.0
        for label, proto in self.prototypes.items():
            score = float(np.dot(emb, proto))
            if score > best_score:
                best_score = score
                best_label = label

        if best_label in {"0", "1", "2"}:
            return int(best_label)
        return best_label


def digitize_snippet(image_path: Path, classifier: VisionTemplateClassifier) -> list[list[Any]]:
    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise FileNotFoundError(f"Unable to read snippet: {image_path}")

    h, w = bgr.shape[:2]
    tile_h = h // ROWS
    cols = max(1, round(w / tile_h))
    tile_w = w // cols

    out: list[list[Any]] = []
    for r in range(ROWS):
        row = []
        for c in range(cols):
            y1, y2 = r * tile_h, (r + 1) * tile_h
            x1, x2 = c * tile_w, (c + 1) * tile_w
            tile = bgr[y1:y2, x1:x2]
            row.append(classifier.predict_tile(tile))
        out.append(row)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Experimental vision tile classifier")
    parser.add_argument("--template-dir", required=True)
    parser.add_argument("--snippet", required=True, help="Single snippet image to classify")
    parser.add_argument("--output", default="vision_snippet_output.json")
    parser.add_argument("--device", default="auto", help="auto|cuda|cpu")
    args = parser.parse_args()

    classifier = VisionTemplateClassifier(device=args.device)
    counts = classifier.fit_from_templates(Path(args.template_dir))
    matrix = digitize_snippet(Path(args.snippet), classifier)

    payload = {
        "template_counts": counts,
        "snippet": str(args.snippet),
        "rows": matrix,
    }

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"Device: {classifier.device}")
    print(f"Templates loaded: {counts}")
    print(f"Saved: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
