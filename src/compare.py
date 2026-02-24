"""
Attention-Based Image Comparison Tool

Compares two medical studies by analyzing shifts in MedGemma's vision encoder
attention between baseline (T0) and follow-up (T1). Modality-agnostic —
works on any imaging type (CXR, CT, MRI, ultrasound, mammography, etc.).

Quantitative evidence:
  - Attention change score (0-1): how much the model's focus shifted
  - Spatial regions of increased/decreased attention
  - Per-quadrant attention distribution

No pixel-level comparison or modality-specific thresholds.
"""

import numpy as np
import PIL.Image
import cv2
from typing import Dict, Any, List, Tuple, Optional
from scipy import ndimage


QUADRANT_LABELS = {
    (0, 0): "upper-left (right lung apex / right upper zone)",
    (0, 1): "upper-right (left lung apex / left upper zone)",
    (1, 0): "lower-left (right lower zone / right costophrenic angle)",
    (1, 1): "lower-right (left lower zone / left costophrenic angle)",
}


def compute_attention_comparison(
    t0_heatmap: np.ndarray,
    t1_heatmap: np.ndarray,
    significance_threshold: float = 0.08,
    min_region_fraction: float = 0.003,
) -> Dict[str, Any]:
    """
    Compare two GradCAM attention heatmaps to identify where the model's
    focus shifted between baseline and follow-up.

    Args:
        t0_heatmap: (H, W) array, values 0-1, from baseline study
        t1_heatmap: (H, W) array, values 0-1, from follow-up study
        significance_threshold: minimum attention change to consider significant
        min_region_fraction: minimum contiguous region size as fraction of image

    Returns:
        Dict with overall assessment, attention_change_score, and findings list.
    """
    # Resize to common resolution for comparison
    target_h, target_w = 256, 256
    t0_r = np.array(PIL.Image.fromarray(
        (t0_heatmap * 255).astype(np.uint8)
    ).resize((target_w, target_h), PIL.Image.BICUBIC)).astype(np.float32) / 255.0
    t1_r = np.array(PIL.Image.fromarray(
        (t1_heatmap * 255).astype(np.uint8)
    ).resize((target_w, target_h), PIL.Image.BICUBIC)).astype(np.float32) / 255.0

    diff = t1_r - t0_r
    abs_diff = np.abs(diff)

    attention_change_score = float(np.mean(abs_diff))

    # Find regions of significant attention increase (new/worsening findings)
    increased_mask = (diff > significance_threshold).astype(np.uint8)
    decreased_mask = (diff < -significance_threshold).astype(np.uint8)

    findings = []
    total_pixels = target_h * target_w

    for mask, direction in [
        (increased_mask, "attention_increased"),
        (decreased_mask, "attention_decreased"),
    ]:
        labeled, n_regions = ndimage.label(mask)
        for region_id in range(1, n_regions + 1):
            region_mask = (labeled == region_id)
            area = int(region_mask.sum())
            fraction = area / total_pixels

            if fraction < min_region_fraction:
                continue

            ys, xs = np.where(region_mask)
            cy, cx = int(np.mean(ys)), int(np.mean(xs))

            mean_change = float(np.mean(diff[region_mask]))

            quadrant_y = 0 if cy < target_h // 2 else 1
            quadrant_x = 0 if cx < target_w // 2 else 1
            spatial_label = QUADRANT_LABELS[(quadrant_y, quadrant_x)]

            if direction == "attention_increased":
                desc = (
                    f"Increased focus in the {spatial_label} region "
                    f"(+{mean_change:.2f}, {fraction*100:.1f}% of image) — "
                    f"possible new or progressing finding."
                )
            else:
                desc = (
                    f"Decreased focus in the {spatial_label} region "
                    f"({mean_change:.2f}, {fraction*100:.1f}% of image) — "
                    f"possible improvement or resolution."
                )

            findings.append({
                "type": "attention_shift",
                "direction": direction,
                "change": "increased" if direction == "attention_increased" else "decreased",
                "spatial_label": spatial_label,
                "centroid_normalized": (round(cx / target_w, 2), round(cy / target_h, 2)),
                "area_fraction": round(fraction, 4),
                "mean_attention_change": round(mean_change, 3),
                "description": desc,
            })

    findings.sort(key=lambda f: abs(f["mean_attention_change"]), reverse=True)

    # Per-quadrant attention summary
    quadrant_summary = {}
    for (qy, qx), label in QUADRANT_LABELS.items():
        y_start = qy * (target_h // 2)
        y_end = y_start + target_h // 2
        x_start = qx * (target_w // 2)
        x_end = x_start + target_w // 2

        t0_q = float(np.mean(t0_r[y_start:y_end, x_start:x_end]))
        t1_q = float(np.mean(t1_r[y_start:y_end, x_start:x_end]))
        quadrant_summary[label] = {
            "t0_attention": round(t0_q, 3),
            "t1_attention": round(t1_q, 3),
            "change": round(t1_q - t0_q, 3),
        }

    # Overall assessment
    n_increased = sum(1 for f in findings if f["direction"] == "attention_increased")
    n_decreased = sum(1 for f in findings if f["direction"] == "attention_decreased")

    if attention_change_score < 0.02:
        overall = "Minimal change between studies — focus areas are largely the same."
    elif n_increased > 0 and n_decreased > 0:
        overall = (
            f"Mixed changes: {n_increased} region(s) with increased focus "
            f"and {n_decreased} region(s) with decreased focus between studies."
        )
    elif n_increased > 0:
        overall = (
            f"Increased focus in {n_increased} region(s) on follow-up, "
            f"suggesting new or progressing findings."
        )
    elif n_decreased > 0:
        overall = (
            f"Decreased focus in {n_decreased} region(s) on follow-up, "
            f"suggesting improvement or resolution."
        )
    else:
        overall = "No significant regional changes detected between studies."

    return {
        "method": "attention_comparison",
        "attention_change_score": round(attention_change_score, 4),
        "overall": overall,
        "attention_findings": findings,
        "quadrant_summary": quadrant_summary,
        "n_increased_regions": n_increased,
        "n_decreased_regions": n_decreased,
    }


def create_attention_diff_overlay(
    image: PIL.Image.Image,
    t0_heatmap: np.ndarray,
    t1_heatmap: np.ndarray,
    alpha: float = 0.5,
    significance_threshold: float = 0.10,
) -> PIL.Image.Image:
    """
    Create a visual overlay showing where attention shifted between T0 and T1.
    Red = attention increased (potential new/worsening findings)
    Blue = attention decreased (potential improvement/resolution)

    Applied on top of the given image (typically the T1 follow-up).
    """
    img_arr = np.array(image.convert("RGB"))
    h, w = img_arr.shape[:2]

    # Resize heatmaps to image dimensions
    t0_r = np.array(PIL.Image.fromarray(
        (t0_heatmap * 255).astype(np.uint8)
    ).resize((w, h), PIL.Image.BICUBIC)).astype(np.float32) / 255.0
    t1_r = np.array(PIL.Image.fromarray(
        (t1_heatmap * 255).astype(np.uint8)
    ).resize((w, h), PIL.Image.BICUBIC)).astype(np.float32) / 255.0

    diff = t1_r - t0_r

    overlay = np.zeros_like(img_arr, dtype=np.float32)

    # Red channel for increased attention
    pos_mask = diff > significance_threshold
    if pos_mask.any():
        intensity = np.clip((diff[pos_mask] - significance_threshold) / (1.0 - significance_threshold), 0, 1)
        overlay[pos_mask, 0] = intensity * 255
        overlay[pos_mask, 1] = intensity * 30
        overlay[pos_mask, 2] = intensity * 30

    # Blue channel for decreased attention
    neg_mask = diff < -significance_threshold
    if neg_mask.any():
        intensity = np.clip((-diff[neg_mask] - significance_threshold) / (1.0 - significance_threshold), 0, 1)
        overlay[neg_mask, 0] = intensity * 30
        overlay[neg_mask, 1] = intensity * 30
        overlay[neg_mask, 2] = intensity * 255

    # Smooth the overlay
    ksize = max(3, min(31, w // 50 * 2 + 1))
    if ksize % 2 == 0:
        ksize += 1
    for c in range(3):
        overlay[:, :, c] = cv2.GaussianBlur(overlay[:, :, c], (ksize, ksize), 0)

    # Blend where overlay is active
    active_mask = pos_mask | neg_mask
    active_mask_3d = np.stack([active_mask] * 3, axis=-1)

    blended = img_arr.astype(np.float32)
    blended[active_mask_3d] = (
        blended[active_mask_3d] * (1 - alpha) + overlay[active_mask_3d] * alpha
    )

    return PIL.Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8))


def format_comparison_text(comparison: Dict[str, Any]) -> str:
    """Format comparison results as concise clinical text for the synthesis prompt."""
    lines = [f"Overall: {comparison.get('overall', 'N/A')}"]
    score = comparison.get("attention_change_score", 0)
    lines.append(f"Change score: {score:.4f} ({'minimal' if score < 0.02 else 'moderate' if score < 0.08 else 'significant'})")

    for finding in comparison.get("attention_findings", [])[:5]:
        lines.append(f"- {finding['description']}")

    return "\n".join(lines)
