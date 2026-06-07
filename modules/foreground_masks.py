from __future__ import annotations

from typing import Optional, Tuple

import cv2
import numpy as np


def frame_to_uint8_rgb(frame: np.ndarray, size: Optional[Tuple[int, int]] = None) -> np.ndarray:
    if frame.dtype in (np.float32, np.float64):
        img = (np.clip(frame, 0.0, 1.0) * 255).astype(np.uint8) if frame.max() <= 1.5 else np.clip(frame, 0, 255).astype(np.uint8)
    else:
        img = frame.astype(np.uint8, copy=False)
    if size is not None and img.shape[:2] != size:
        img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    return img


def rgb_object_saliency_mask(frame_rgb: np.ndarray) -> Optional[np.ndarray]:
    h, w = frame_rgb.shape[:2]
    if h < 32 or w < 32:
        return None

    img = frame_to_uint8_rgb(frame_rgb)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    lightness = lab[:, :, 0]
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    saturation = hsv[:, :, 1].astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    edge_dilated = cv2.dilate(
        (edges > 0).astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    ) > 0

    yy, xx = np.mgrid[0:h, 0:w]
    center_x = w * 0.42
    center_y = h * 0.58
    central = (((xx - center_x) / (w * 0.40)) ** 2 + ((yy - center_y) / (h * 0.46)) ** 2) < 1.0
    not_border = (xx > w * 0.03) & (xx < w * 0.82) & (yy > h * 0.06) & (yy < h * 0.96)
    valid_center = central & not_border
    if int(np.sum(valid_center)) < 100:
        return None

    border = max(8, int(min(h, w) * 0.04))
    border_pixels = np.concatenate(
        [
            img[:border].reshape(-1, 3),
            img[-border:].reshape(-1, 3),
            img[:, :border].reshape(-1, 3),
            img[:, -border:].reshape(-1, 3),
        ],
        axis=0,
    ).astype(np.float32)
    bg_median = np.median(border_pixels, axis=0)
    color_dist = np.linalg.norm(img.astype(np.float32) - bg_median, axis=2)

    central_lightness = lightness[valid_center]
    dark_core = (lightness < np.percentile(central_lightness, 30)) & valid_center
    edge_core = (lightness < np.percentile(central_lightness, 43)) & edge_dilated & valid_center

    blurred_edges = cv2.GaussianBlur(edges, (5, 5), 0)
    saliency = (
        0.55 * color_dist / (np.percentile(color_dist, 95) + 1e-6)
        + 0.30 * (blurred_edges.astype(np.float32) / 255.0)
        + 0.15 * saturation / (np.percentile(saturation, 95) + 1e-6)
    )
    saliency = np.clip(saliency, 0.0, 1.0)
    saliency_mask = saliency >= max(0.24, float(np.percentile(saliency[valid_center], 68)))

    candidate = (dark_core | edge_core | saliency_mask) & valid_center
    candidate &= ~(
        (lightness > np.percentile(lightness, 72))
        & (blurred_edges < 10)
        & (yy > h * 0.54)
    )

    candidate_u8 = (candidate.astype(np.uint8) * 255)
    candidate_u8 = cv2.morphologyEx(
        candidate_u8,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=1,
    )
    candidate_u8 = cv2.morphologyEx(
        candidate_u8,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        (candidate_u8 > 0).astype(np.uint8), connectivity=8
    )
    scored = []
    min_area = max(80, int(h * w * 0.00035))
    global_dark_cut = float(np.percentile(lightness, 48))
    for label in range(1, num_labels):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, bw, bh, _ = stats[label]
        comp = labels == label
        cx, cy = centroids[label]
        center_dist = ((cx - center_x) / (w * 0.45)) ** 2 + ((cy - center_y) / (h * 0.50)) ** 2
        shape_score = min(2.0, max(0.35, bh / max(float(bw), 1.0)))
        edge_mean = float(np.mean(edges[comp] > 0))
        dark_frac = float(np.mean(lightness[comp] < global_dark_cut))
        contrast = float(np.mean(color_dist[comp]) / (np.percentile(color_dist, 95) + 1e-6))
        score = area * (0.75 + 1.35 * edge_mean + 0.85 * dark_frac + 0.35 * contrast)
        score *= shape_score * max(0.12, 1.35 - center_dist)
        if x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2:
            score *= 0.15
        scored.append((score, label, (int(x), int(y), int(bw), int(bh))))

    if not scored:
        return None

    scored.sort(reverse=True)
    best_score, _, best_box = scored[0]
    bx, by, bw, bh = best_box
    selected = np.zeros((h, w), dtype=bool)
    for score, label, box in scored[:12]:
        x, y, cw, ch = box
        near_best = (
            x < bx + bw + w * 0.06
            and x + cw > bx - w * 0.06
            and y < by + bh + h * 0.08
            and y + ch > by - h * 0.08
        )
        if score >= best_score * 0.055 or (near_best and score >= best_score * 0.018):
            selected |= labels == label

    if float(np.mean(selected)) < 0.006:
        return None

    selected = cv2.dilate(
        selected.astype(np.uint8),
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        iterations=1,
    ) > 0
    return selected


def _depth_valley_cutoff(depth_values: np.ndarray, max_percentile: float) -> float:
    """Find the natural depth cutoff between foreground and background.

    Builds a 1D histogram across the FULL depth range and looks for a clear
    valley separating the near (foreground) hump from the far (background)
    hump.  If no clean valley exists, falls back to max_percentile.

    Robust to either hump being dominant: scans the full bin range, finds
    pairs of significant peaks (≥ 25% of global max, separated by ≥ 4 bins),
    and cuts at the lowest-density bin between the two leftmost peaks.
    """
    if len(depth_values) < 200:
        return float(np.percentile(depth_values, max_percentile))

    # Use the full sensible range for the histogram (1% to 99.5% percentile)
    # so we don't miss the foreground hump in background-dominated scenes.
    p_lo = float(np.percentile(depth_values, 1.0))
    p_hi_full = float(np.percentile(depth_values, 99.5))
    p_cap = float(np.percentile(depth_values, max_percentile))
    if p_hi_full - p_lo < 1e-6:
        return p_cap

    n_bins = 60
    hist, edges = np.histogram(depth_values, bins=n_bins, range=(p_lo, p_hi_full))
    smooth = np.convolve(hist.astype(np.float64), np.array([0.25, 0.5, 0.25]), mode="same")

    if smooth.max() <= 0:
        return p_cap

    # Find local-max bins above 15% of the global max (catches secondary humps
    # even when one mode dominates).  We then require ANY accepted pair to
    # have a real valley separating them — this filters out shoulder noise
    # in unimodal distributions.
    peak_thr = smooth.max() * 0.15
    peaks = []
    # Include boundary bins as candidate peaks: a high-density first/last bin
    # is a real mode (the wall hump on a perfectly flat scene, e.g.).
    if smooth[0] >= peak_thr and smooth[0] >= smooth[1]:
        peaks.append(0)
    for i in range(1, len(smooth) - 1):
        if smooth[i] >= peak_thr and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            peaks.append(i)
    if smooth[-1] >= peak_thr and smooth[-1] >= smooth[-2]:
        peaks.append(len(smooth) - 1)
    if len(peaks) >= 2:
        merged = [peaks[0]]
        for p in peaks[1:]:
            if p - merged[-1] >= 4:
                merged.append(p)
        peaks = merged

    if len(peaks) < 2:
        return p_cap  # unimodal — fall back to percentile

    # Look for the leftmost valid (peak_left, peak_right) pair: valley between
    # them must be ≤ 50% of the smaller peak height.  This keeps Gaussian
    # shoulders / noisy ripples in unimodal distributions from triggering.
    chosen = None
    for li in range(len(peaks)):
        for ri in range(li + 1, len(peaks)):
            pl, pr = peaks[li], peaks[ri]
            valley_min = float(np.min(smooth[pl + 1: pr]))
            min_peak = float(min(smooth[pl], smooth[pr]))
            if valley_min <= min_peak * 0.5:
                chosen = (pl, pr)
                break
        if chosen is not None:
            break
    if chosen is None:
        return p_cap  # peaks exist but no real valley — treat as unimodal

    p_left, p_right = chosen
    valley_idx = p_left + int(np.argmin(smooth[p_left + 1: p_right])) + 1
    cutoff = float(0.5 * (edges[valley_idx] + edges[valley_idx + 1]))
    return min(cutoff, p_cap)


def estimate_foreground_masks(frames, depth_maps, max_depth_percentile: float = 85.0):
    masks = []
    for i, depth in enumerate(depth_maps):
        h, w = depth.shape[:2]
        finite = np.isfinite(depth) & (depth > 1e-6)
        if int(np.sum(finite)) < 500:
            masks.append(np.ones((h, w), dtype=bool))
            continue

        vals = depth[finite]
        # Adaptive cut: prefer the natural valley between foreground/background.
        # Falls back to max_depth_percentile when distribution is unimodal.
        near_cut = _depth_valley_cutoff(vals, max_depth_percentile)
        low_cut = float(np.percentile(vals, 0.5))
        mask = finite & (depth <= near_cut) & (depth >= low_cut)

        border_x = max(4, int(w * 0.025))
        border_y = max(4, int(h * 0.025))
        mask[:, :border_x] = False
        mask[:, w - border_x:] = False
        mask[:border_y, :] = False
        mask[h - border_y:, :] = False

        mask_u8 = (mask.astype(np.uint8) * 255)
        mask_u8 = cv2.morphologyEx(
            mask_u8,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
            iterations=2,
        )
        mask_u8 = cv2.morphologyEx(
            mask_u8,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            (mask_u8 > 0).astype(np.uint8), connectivity=8
        )
        if num_labels <= 1:
            selected = mask_u8 > 0
        else:
            center_mask = np.zeros((h, w), dtype=bool)
            x0, x1 = int(w * 0.16), int(w * 0.84)
            y0, y1 = int(h * 0.06), int(h * 0.94)
            center_mask[y0:y1, x0:x1] = True

            scored = []
            min_area = max(200, int(h * w * 0.0015))
            for label in range(1, num_labels):
                area = int(stats[label, cv2.CC_STAT_AREA])
                if area < min_area:
                    continue
                comp = labels == label
                overlap = float(np.sum(comp & center_mask)) / max(area, 1)
                cx, cy = centroids[label]
                center_dist = np.sqrt(((cx - w / 2) / (w / 2)) ** 2 + ((cy - h / 2) / (h / 2)) ** 2)
                if overlap < 0.03 and center_dist > 0.85:
                    continue
                score = area * (0.55 + 2.0 * overlap) * max(0.25, 1.4 - center_dist)
                scored.append((score, label))

            if not scored:
                selected = mask_u8 > 0
            else:
                scored.sort(reverse=True)
                best = scored[0][0]
                keep_labels = [label for score, label in scored[:5] if score >= best * 0.18]
                selected = np.isin(labels, keep_labels)

        if float(np.mean(selected)) < 0.015:
            selected = mask_u8 > 0

        if frames is not None and i < len(frames):
            rgb_mask = rgb_object_saliency_mask(frame_to_uint8_rgb(frames[i], size=(h, w)))
            if rgb_mask is not None:
                rgb_coverage = float(np.mean(rgb_mask))
                if 0.006 <= rgb_coverage <= 0.55:
                    rgb_dilated = cv2.dilate(
                        rgb_mask.astype(np.uint8),
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)),
                        iterations=1,
                    ) > 0
                    refined = selected & rgb_dilated
                    if float(np.mean(refined)) >= 0.008:
                        selected = refined
                    elif float(np.mean(selected & rgb_mask)) >= rgb_coverage * 0.12:
                        selected = (selected & rgb_dilated) | rgb_mask

        selected = cv2.dilate(
            selected.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            iterations=1,
        ) > 0
        masks.append(selected)

    return masks
