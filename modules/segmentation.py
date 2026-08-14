import cv2
import numpy as np
import json
import os
from skimage.morphology import skeletonize


DEFAULT_PARAMS = {
    "blur_r": 2,

    "h_min": 0,
    "h_max": 135,
    "green_s_min": 170,
    "green_v_min": 73,

    "white_s_max": 99,
    "white_v_min": 125,
    "white_near_r": 14,

    "dark_v_max": 95,

    "glare_s_max": 95,
    "glare_v_min": 65,
    "glare_v_max": 170,

    "near_r": 5,

    "open_r": 1,
    "open_iter": 1,
    "close_r": 4,
    "close_iter": 2,

    "use_fill_holes": 1,

    "min_area": 250,
    "min_len": 45,
    "min_ratio_x10": 18,

    "line_thick": 2
}


def load_params_json(params_path=None):
    params = DEFAULT_PARAMS.copy()

    if params_path is None:
        print("[INFO] Khong dung params.json, su dung DEFAULT_PARAMS.")
        return params

    if not os.path.exists(params_path):
        print(f"[WARNING] Khong tim thay params.json: {params_path}")
        print("[INFO] Su dung DEFAULT_PARAMS.")
        return params

    with open(params_path, "r", encoding="utf-8") as f:
        loaded_params = json.load(f)

    for k, v in loaded_params.items():
        params[k] = v

    for k in params.keys():
        if params[k] is not None:
            try:
                params[k] = int(params[k])
            except Exception:
                pass

    print("[INFO] Da load params.json:")
    print(json.dumps(params, ensure_ascii=False, indent=4))

    return params


def fill_holes(mask):
    mask_bin = np.where(mask > 0, 255, 0).astype(np.uint8)
    h, w = mask_bin.shape

    padded = cv2.copyMakeBorder(mask_bin, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    flood = padded.copy()
    flood_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)

    cv2.floodFill(flood, flood_mask, (0, 0), 255)
    flood_inv = cv2.bitwise_not(flood)
    flood_inv = flood_inv[1:h + 1, 1:w + 1]

    filled = cv2.bitwise_or(mask_bin, flood_inv)
    return filled


def remove_small_components(mask, min_area=300):
    mask_bin = np.where(mask > 0, 255, 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_bin,
        connectivity=8
    )

    clean = np.zeros_like(mask_bin)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area >= min_area:
            clean[labels == i] = 255

    return clean


def keep_wire_like_components(mask, min_area=300, min_len=40, min_ratio=2.0):
    mask_bin = np.where(mask > 0, 255, 0).astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask_bin,
        connectivity=8
    )

    clean = np.zeros_like(mask_bin)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        component = np.zeros_like(mask_bin)
        component[labels == i] = 255

        contours, _ = cv2.findContours(
            component,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if not contours:
            continue

        cnt = max(contours, key=cv2.contourArea)

        rect = cv2.minAreaRect(cnt)
        (_, _), (rw, rh), _ = rect

        long_side = max(rw, rh)
        short_side = max(min(rw, rh), 1.0)

        ratio = long_side / short_side

        if long_side >= min_len and ratio >= min_ratio:
            clean[labels == i] = 255

    return clean


def odd_kernel_from_radius(radius):
    return 2 * int(radius) + 1


def make_kernel(radius):
    k = odd_kernel_from_radius(radius)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def segment_black_wires_white_bg(image_bgr, params=None, return_debug=False):
    if params is None:
        params = DEFAULT_PARAMS.copy()
    else:
        merged = DEFAULT_PARAMS.copy()
        merged.update(params)
        params = merged

    img = image_bgr.copy()

    blur_r = int(params["blur_r"])

    if blur_r > 0:
        blur_k = odd_kernel_from_radius(blur_r)
        img_proc = cv2.GaussianBlur(img, (blur_k, blur_k), 0)
    else:
        img_proc = img.copy()

    hsv = cv2.cvtColor(img_proc, cv2.COLOR_BGR2HSV)
    H, S, V = cv2.split(hsv)

    lower_green = np.array(
        [
            int(params["h_min"]),
            int(params["green_s_min"]),
            int(params["green_v_min"])
        ],
        dtype=np.uint8
    )

    upper_green = np.array(
        [
            int(params["h_max"]),
            255,
            255
        ],
        dtype=np.uint8
    )

    green_mask = cv2.inRange(hsv, lower_green, upper_green)
    not_green = cv2.bitwise_not(green_mask)

    white_s_max = int(params["white_s_max"])
    white_v_min = int(params["white_v_min"])

    white_s_mask = cv2.inRange(S, 0, white_s_max)
    white_v_mask = cv2.inRange(V, white_v_min, 255)

    white_mask = cv2.bitwise_and(white_s_mask, white_v_mask)
    white_mask = cv2.bitwise_and(white_mask, not_green)

    white_mask = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_CLOSE,
        make_kernel(2),
        iterations=1
    )

    white_mask = fill_holes(white_mask)
    white_mask = remove_small_components(white_mask, min_area=150)

    white_near_r = int(params["white_near_r"])

    if white_near_r > 0:
        kernel_white_near = make_kernel(white_near_r)
        near_white = cv2.dilate(
            white_mask,
            kernel_white_near,
            iterations=1
        )
    else:
        near_white = white_mask.copy()

    dark_core = cv2.inRange(V, 0, int(params["dark_v_max"]))
    dark_core = cv2.bitwise_and(dark_core, not_green)
    dark_core = cv2.bitwise_and(dark_core, near_white)

    glare_s_mask = cv2.inRange(S, 0, int(params["glare_s_max"]))

    glare_v_min = int(params["glare_v_min"])
    glare_v_max = int(params["glare_v_max"])

    if glare_v_min > glare_v_max:
        glare_v_min, glare_v_max = glare_v_max, glare_v_min

    glare_v_mask = cv2.inRange(V, glare_v_min, glare_v_max)

    glare_candidate = cv2.bitwise_and(glare_s_mask, glare_v_mask)
    glare_candidate = cv2.bitwise_and(glare_candidate, not_green)
    glare_candidate = cv2.bitwise_and(glare_candidate, near_white)

    near_r = int(params["near_r"])

    if near_r > 0:
        kernel_near = make_kernel(near_r)
        near_dark_core = cv2.dilate(
            dark_core,
            kernel_near,
            iterations=1
        )
    else:
        near_dark_core = dark_core.copy()

    glare_near_wire = cv2.bitwise_and(glare_candidate, near_dark_core)

    wire_mask = cv2.bitwise_or(dark_core, glare_near_wire)

    open_r = int(params["open_r"])
    open_iter = int(params["open_iter"])

    if open_r > 0 and open_iter > 0:
        kernel_open = make_kernel(open_r)
        wire_mask = cv2.morphologyEx(
            wire_mask,
            cv2.MORPH_OPEN,
            kernel_open,
            iterations=open_iter
        )

    close_r = int(params["close_r"])
    close_iter = int(params["close_iter"])

    if close_r > 0 and close_iter > 0:
        kernel_close = make_kernel(close_r)
        wire_mask = cv2.morphologyEx(
            wire_mask,
            cv2.MORPH_CLOSE,
            kernel_close,
            iterations=close_iter
        )

    if int(params["use_fill_holes"]) == 1:
        wire_mask = fill_holes(wire_mask)

    min_area = int(params["min_area"])

    if min_area > 0:
        wire_mask = remove_small_components(wire_mask, min_area=min_area)

    min_ratio = params.get("min_ratio_x10", 40) / 10.0

    wire_mask = keep_wire_like_components(
        wire_mask,
        min_area=min_area,
        min_len=params.get("min_len", 25),
        min_ratio=min_ratio
    )

    debug = {
        "green_mask": green_mask,
        "not_green": not_green,
        "white_mask": white_mask,
        "near_white": near_white,
        "dark_core": dark_core,
        "glare_candidate": glare_candidate,
        "near_dark_core": near_dark_core,
        "glare_near_wire": glare_near_wire,
        "wire_mask": wire_mask
    }

    if return_debug:
        return wire_mask, debug

    return wire_mask


def measure_thickness(mask, px_per_mm=None):
    bin_mask = (mask > 0).astype(np.uint8)

    dist = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)

    skeleton = skeletonize(bin_mask > 0)

    radii_px = dist[skeleton]

    thickness_px = 2.0 * radii_px

    thickness_px = thickness_px[thickness_px > 2]

    result = {
        "count_points": int(len(thickness_px)),
        "mean_thickness_px": float(np.mean(thickness_px)) if len(thickness_px) > 0 else None,
        "median_thickness_px": float(np.median(thickness_px)) if len(thickness_px) > 0 else None,
        "min_thickness_px": float(np.min(thickness_px)) if len(thickness_px) > 0 else None,
        "max_thickness_px": float(np.max(thickness_px)) if len(thickness_px) > 0 else None,
        "p10_thickness_px": float(np.percentile(thickness_px, 10)) if len(thickness_px) > 0 else None,
        "p90_thickness_px": float(np.percentile(thickness_px, 90)) if len(thickness_px) > 0 else None,
    }

    if px_per_mm is not None and px_per_mm > 0 and len(thickness_px) > 0:
        result.update({
            "mean_thickness_mm": result["mean_thickness_px"] / px_per_mm,
            "median_thickness_mm": result["median_thickness_px"] / px_per_mm,
            "min_thickness_mm": result["min_thickness_px"] / px_per_mm,
            "max_thickness_mm": result["max_thickness_px"] / px_per_mm,
            "p10_thickness_mm": result["p10_thickness_px"] / px_per_mm,
            "p90_thickness_mm": result["p90_thickness_px"] / px_per_mm,
        })

    return result, dist, skeleton


def measure_each_component(mask, px_per_mm=None, min_area=300):
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8
    )

    results = []

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        if area < min_area:
            continue

        comp_mask = np.zeros_like(mask)
        comp_mask[labels == i] = 255

        result, _, _ = measure_thickness(
            comp_mask,
            px_per_mm=px_per_mm
        )

        x = stats[i, cv2.CC_STAT_LEFT]
        y = stats[i, cv2.CC_STAT_TOP]
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]

        result["component_id"] = int(i)
        result["area_px"] = int(area)
        result["bbox"] = [int(x), int(y), int(w), int(h)]

        results.append(result)

    return results


def draw_yellow_contours(image_bgr, mask, thickness=2):
    overlay = image_bgr.copy()

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    cv2.drawContours(
        overlay,
        contours,
        contourIdx=-1,
        color=(0, 255, 255),
        thickness=thickness,
        lineType=cv2.LINE_8
    )

    return overlay


def visualize(image_bgr, mask, dist, skeleton, contour_img=None):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARNING] matplotlib not installed, skipping visualization.")
        return

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    thickness_map = dist * 2.0
    thickness_show = cv2.normalize(
        thickness_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )
    thickness_show = thickness_show.astype(np.uint8)
    thickness_color = cv2.applyColorMap(thickness_show, cv2.COLORMAP_JET)

    overlay = image_bgr.copy()
    overlay[skeleton] = [0, 0, 255]
    overlay_rgb = cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)

    if contour_img is None:
        contour_img = draw_yellow_contours(image_bgr, mask, thickness=2)

    contour_rgb = cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(18, 10))

    plt.subplot(2, 3, 1)
    plt.title("Original")
    plt.imshow(image_rgb)
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.title("Wire Mask")
    plt.imshow(mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.title("Yellow Contour")
    plt.imshow(contour_rgb)
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title("Skeleton Overlay")
    plt.imshow(overlay_rgb)
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title("Thickness Heatmap")
    plt.imshow(cv2.cvtColor(thickness_color, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.tight_layout()
    plt.show()


def save_debug_images(image_bgr, mask, dist, skeleton, debug=None, params=None):
    output_dir = "measure_output"
    os.makedirs(output_dir, exist_ok=True)

    cv2.imwrite(os.path.join(output_dir, "01_mask_wire.png"), mask)

    overlay = image_bgr.copy()
    overlay[skeleton] = [0, 0, 255]
    cv2.imwrite(os.path.join(output_dir, "02_skeleton_overlay.png"), overlay)

    thickness_map = dist * 2.0
    thickness_show = cv2.normalize(
        thickness_map,
        None,
        0,
        255,
        cv2.NORM_MINMAX
    )
    thickness_show = thickness_show.astype(np.uint8)
    thickness_color = cv2.applyColorMap(thickness_show, cv2.COLORMAP_JET)
    cv2.imwrite(os.path.join(output_dir, "03_thickness_heatmap.png"), thickness_color)

    line_thick = 2
    if params is not None:
        line_thick = int(params.get("line_thick", 2))

    contour_img = draw_yellow_contours(
        image_bgr,
        mask,
        thickness=line_thick
    )
    cv2.imwrite(os.path.join(output_dir, "04_yellow_contour.png"), contour_img)

    if debug is not None:
        cv2.imwrite(os.path.join(output_dir, "05_green_mask.png"), debug["green_mask"])
        cv2.imwrite(os.path.join(output_dir, "06_not_green.png"), debug["not_green"])
        cv2.imwrite(os.path.join(output_dir, "07_dark_core.png"), debug["dark_core"])
        cv2.imwrite(os.path.join(output_dir, "08_glare_candidate.png"), debug["glare_candidate"])
        cv2.imwrite(os.path.join(output_dir, "09_glare_near_wire.png"), debug["glare_near_wire"])

    if params is not None:
        with open(os.path.join(output_dir, "used_params.json"), "w", encoding="utf-8") as f:
            json.dump(params, f, ensure_ascii=False, indent=4)

    print(f"[SAVE] Da luu anh debug vao thu muc: {output_dir}")