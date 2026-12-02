"""Color range calibration from rectangular samples; independent of Qt."""
import math
import cv2
import numpy as np


def display_rect_to_image(start, end, image_size, display_size):
    """Convert a drag within a displayed pixmap into half-open image bounds."""
    w, h = image_size
    dw, dh = display_size
    if min(w, h, dw, dh) <= 0:
        raise ValueError("Image/display dimensions must be positive.")
    ax, bx = sorted((max(0.0, min(dw, start[0])), max(0.0, min(dw, end[0]))))
    ay, by = sorted((max(0.0, min(dh, start[1])), max(0.0, min(dh, end[1]))))
    if ax == bx or ay == by:
        raise ValueError("Sample rectangle must have positive area.")
    x1, y1 = math.floor(ax * w / dw), math.floor(ay * h / dh)
    x2, y2 = min(w, math.ceil(bx * w / dw)), min(h, math.ceil(by * h / dh))
    return x1, y1, x2, y2


def estimate_color_range(sample_bgr, mode="HSV", hue_scale=255,
                         tolerance=25, trim_percent=2):
    """Return Lower/Upper from a sample, rejecting optional tail outliers.

    RGB and S/V use percentiles. Hue uses the shortest circular arc containing
    (100 - 2*trim_percent)% of chromatic sample pixels. A wrap is represented
    as Lower H > Upper H. Neutral samples leave Hue unrestricted.
    """
    sample = np.asarray(sample_bgr)
    if sample.dtype != np.uint8 or sample.ndim != 3 or sample.shape[2] != 3 or not sample.size:
        raise ValueError("Sample must be a non-empty uint8 BGR image.")
    mode = str(mode).upper()
    if mode not in ("HSV", "RGB") or hue_scale not in (179, 255):
        raise ValueError("Use HSV/RGB and hue_scale 179 or 255.")
    if not 0 <= tolerance <= 255 or not 0 <= trim_percent < 50:
        raise ValueError("Invalid tolerance or outlier percentage.")
    tolerance = int(tolerance)
    pixels = cv2.cvtColor(sample, cv2.COLOR_BGR2HSV if mode == "HSV" else cv2.COLOR_BGR2RGB)
    if mode == "HSV":
        pixels[:, :, 0] = (pixels[:, :, 0].astype(np.float32) * hue_scale / 179).astype(np.uint8)
    flat = pixels.reshape(-1, 3)
    low = np.floor(np.percentile(flat, trim_percent, axis=0)).astype(int) - tolerance
    high = np.ceil(np.percentile(flat, 100 - trim_percent, axis=0)).astype(int) + tolerance
    low, high = np.clip(low, 0, 255), np.clip(high, 0, 255)
    if mode == "HSV":
        hues = flat[(flat[:, 1] >= 20) & (flat[:, 2] >= 20), 0]
        period = hue_scale + 1
        if not len(hues):
            low[0], high[0] = 0, hue_scale
        else:
            hues = np.sort(hues.astype(np.int32))
            n = len(hues)
            keep = max(1, int(math.ceil(n * (1 - 2 * trim_percent / 100))))
            doubled = np.concatenate((hues, hues + period))
            widths = doubled[keep - 1:keep - 1 + n] - doubled[:n]
            index = int(np.argmin(widths))
            begin, end = int(doubled[index]), int(doubled[index + keep - 1])
            if end - begin + 2 * tolerance >= hue_scale:
                low[0], high[0] = 0, hue_scale
            else:
                low[0], high[0] = (begin - tolerance) % period, (end + tolerance) % period
    return low.tolist(), high.tolist()
