import cv2
import numpy as np
from skimage.morphology import skeletonize
from modules.wire_measure import clean_binary_mask, skeleton_endpoints, dijkstra_on_skeleton, OFFSETS_8


def _smooth_mask(mask, kernel=3):
    kernel_size = max(3, kernel)
    if kernel_size % 2 == 0:
        kernel_size += 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, se)


def longest_geodesic_path(skel):
    endpoints = skeleton_endpoints(skel)
    if len(endpoints) < 2:
        return None
    e0 = endpoints[0]
    dist_from_e0 = dijkstra_on_skeleton(skel, e0)
    f1 = None
    best_d = -1.0
    for ep in endpoints:
        d = dist_from_e0[ep[0], ep[1]]
        if np.isfinite(d) and d > best_d:
            best_d = d
            f1 = ep
    if f1 is None:
        return None
    dist_from_f1 = dijkstra_on_skeleton(skel, f1)
    f2 = None
    best_d = -1.0
    for ep in endpoints:
        d = dist_from_f1[ep[0], ep[1]]
        if np.isfinite(d) and d > best_d:
            best_d = d
            f2 = ep
    if f2 is None:
        return None
    return reconstruct_path(dist_from_f1, f2)


def skeleton_junctions(skel):
    skel = skel.astype(np.uint8)
    h, w = skel.shape
    junctions = []

    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if skel[y, x]:
                neighborhood = skel[y - 1:y + 2, x - 1:x + 2]
                neighbors = np.count_nonzero(neighborhood) - 1
                if neighbors >= 3:
                    junctions.append((y, x))

    return junctions


def reconstruct_path(dist_map, end_yx):
    h, w = dist_map.shape
    path = []
    y, x = end_yx
    if not np.isfinite(dist_map[y, x]):
        return path
    path.append((y, x))
    while dist_map[y, x] > 0:
        best_d = dist_map[y, x]
        best_yx = None
        for dy, dx, _ in OFFSETS_8:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w:
                d = dist_map[ny, nx]
                if d < best_d:
                    best_d = d
                    best_yx = (ny, nx)
        if best_yx is None:
            break
        y, x = best_yx
        path.append((y, x))
    return path


def visualize_length_measurement(clean_mask, skel, path_pixels):
    overlay = np.zeros((*clean_mask.shape, 3), dtype=np.uint8)
    overlay[skel] = (255, 255, 255)
    for y, x in path_pixels:
        overlay[y, x] = (0, 255, 0)
    return overlay


def measure_length_from_mask(mask, px_per_mm=None, trim_fraction=0.2):
    clean = clean_binary_mask(mask)

    if np.count_nonzero(clean) == 0:
        return None

    clean = _smooth_mask(clean.astype(np.uint8), kernel=3)

    cv2.imwrite("debug_clean_mask.png", (clean > 0).astype(np.uint8) * 255)

    skel = skeletonize(clean > 0)
    if np.count_nonzero(skel) == 0:
        return None

    cv2.imwrite("debug_skeleton.png", skel.astype(np.uint8) * 255)

    path_pixels = longest_geodesic_path(skel)
    if path_pixels is None or len(path_pixels) < 2:
        return None

    p1, p2 = path_pixels[0], path_pixels[-1]
    dist_map = dijkstra_on_skeleton(skel, p1)
    length_px = float(dist_map[p2[0], p2[1]])

    if not np.isfinite(length_px) or length_px <= 0:
        return None

    length_mm = length_px / px_per_mm if px_per_mm is not None and px_per_mm > 0 else None

    overlay = visualize_length_measurement(clean, skel, path_pixels)

    junctions = skeleton_junctions(skel)

    return {
        "length_px": length_px,
        "length_mm": length_mm,
        "skeleton": skel,
        "junctions": junctions,
        "endpoints": skeleton_endpoints(skel),
        "clean_mask": clean,
        "overlay": overlay,
        "path_pixels": path_pixels,
        "num_points": int(np.count_nonzero(skel)),
    }


def _box_iou_xyxy(box1, box2):
    x1 = max(float(box1[0]), float(box2[0]))
    y1 = max(float(box1[1]), float(box2[1]))
    x2 = min(float(box1[2]), float(box2[2]))
    y2 = min(float(box1[3]), float(box2[3]))

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h

    area1 = max(0.0, float(box1[2]) - float(box1[0])) * max(0.0, float(box1[3]) - float(box1[1]))
    area2 = max(0.0, float(box2[2]) - float(box2[0])) * max(0.0, float(box2[3]) - float(box2[1]))
    union = area1 + area2 - inter

    if union <= 0:
        return 0.0
    return inter / union


def _select_skeleton_component(skeleton, fix_roi_crop):
    fx1, fy1, fx2, fy2 = fix_roi_crop
    skel_uint8 = (skeleton > 0).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(skel_uint8, connectivity=8)
    if num_labels <= 1:
        return None

    roi_mask = np.zeros_like(skeleton, dtype=bool)
    roi_mask[fy1:fy2, fx1:fx2] = True

    best_label = -1
    best_overlap = 0
    for label_id in range(1, num_labels):
        component = (labels == label_id) & skeleton
        overlap = np.count_nonzero(component & roi_mask)
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = label_id

    if best_label < 1 or best_overlap == 0:
        return None
    return (labels == best_label) & skeleton


def _find_skeleton_roi_intersections(skeleton, fix_roi_crop):
    fx1, fy1, fx2, fy2 = fix_roi_crop
    roi_skel = np.zeros_like(skeleton, dtype=bool)
    roi_skel[fy1:fy2, fx1:fx2] = skeleton[fy1:fy2, fx1:fx2]
    if np.count_nonzero(roi_skel) == 0:
        return None
    endpts = skeleton_endpoints(roi_skel)
    if len(endpts) < 2:
        return None
    best_d2 = -1
    best_pair = None
    for i in range(len(endpts)):
        for j in range(i + 1, len(endpts)):
            d2 = (endpts[i][0] - endpts[j][0])**2 + (endpts[i][1] - endpts[j][1])**2
            if d2 > best_d2:
                best_d2 = d2
                best_pair = (endpts[i], endpts[j])
    return best_pair


def _snap_to_skeleton(point_yx, skel):
    sy, sx = point_yx
    ys, xs = np.where(skel)
    if len(ys) == 0:
        return None
    dists = (ys - sy) ** 2 + (xs - sx) ** 2
    min_idx = np.argmin(dists)
    return (ys[min_idx], xs[min_idx])


def _run_yolo_for_endpoint(model, crop_image, class_id, conf=0.25):
    results = model.predict(
        source=crop_image,
        conf=conf,
        iou=0.30,
        imgsz=640,
        retina_masks=False,
        verbose=False,
    )

    detections = []
    if len(results) > 0 and results[0].boxes is not None:
        for i in range(len(results[0].boxes)):
            if class_id is not None:
                if int(results[0].boxes.cls[i]) != class_id:
                    continue
            bx1, by1, bx2, by2 = map(int, results[0].boxes.xyxy[i].tolist())
            cx = (bx1 + bx2) // 2
            cy = (by1 + by2) // 2
            conf = float(results[0].boxes.conf[i])
            detections.append((cx, cy, conf, (bx1, by1, bx2, by2)))

    detections.sort(key=lambda x: x[2], reverse=True)
    kept = []
    for cx, cy, conf, bbox in detections:
        is_dup = False
        for _, _, _, kept_bbox in kept:
            if _box_iou_xyxy(bbox, kept_bbox) >= 0.5:
                is_dup = True
                break
        if not is_dup:
            kept.append((cx, cy, conf, bbox))
    return kept


def measure_fixed_length(crop_image, crop_mask, px_per_mm, roi_def, fix_roi_crop, endpoint_model):
    h, w = crop_mask.shape[:2]
    class_id2 = roi_def.get("class_id2")
    conf = roi_def.get("confidence", 0.25)

    crop_mask = _smooth_mask((crop_mask > 0).astype(np.uint8), kernel=3)

    cv2.imwrite("debug_fixed_crop_mask.png", crop_mask.astype(np.uint8) * 255)

    full_skel = skeletonize(crop_mask > 0)
    if np.count_nonzero(full_skel) == 0:
        return None

    selected_skel = _select_skeleton_component(full_skel, fix_roi_crop)
    if selected_skel is None:
        return None

    path_pixels_path = longest_geodesic_path(selected_skel)
    if path_pixels_path is None or len(path_pixels_path) < 2:
        return None
    clean_path = np.zeros_like(selected_skel, dtype=bool)
    for y, x in path_pixels_path:
        clean_path[y, x] = True
    selected_skel = clean_path

    cv2.imwrite("debug_fixed_skeleton.png", selected_skel.astype(np.uint8) * 255)

    ref_pts = _find_skeleton_roi_intersections(selected_skel, fix_roi_crop)
    if ref_pts is None:
        return None

    all_eps = _run_yolo_for_endpoint(endpoint_model, crop_image, class_id2, conf=conf)
    if len(all_eps) < 2:
        return None

    ref1, ref2 = ref_pts
    used = set()

    def closest_idx(ref):
        best_i, best_d = -1, float("inf")
        for i, (cx, cy, _, _) in enumerate(all_eps):
            if i in used:
                continue
            d = (cy - ref[0])**2 + (cx - ref[1])**2
            if d < best_d:
                best_i, best_d = i, d
        if best_i >= 0:
            used.add(best_i)
        return best_i

    i1 = closest_idx(ref1)
    i2 = closest_idx(ref2)
    if i1 < 0 or i2 < 0:
        return None

    cx1, cy1, conf1, box1 = all_eps[i1]
    cx2, cy2, conf2, box2 = all_eps[i2]
    if (cx1, cy1) == (cx2, cy2):
        return None
    avg_conf = (conf1 + conf2) / 2.0

    p1 = _snap_to_skeleton((cy1, cx1), selected_skel)
    p2 = _snap_to_skeleton((cy2, cx2), selected_skel)
    if p1 is None or p2 is None or p1 == p2:
        return None

    dist_map = dijkstra_on_skeleton(selected_skel, p1)
    length_px = float(dist_map[p2[0], p2[1]])
    if not np.isfinite(length_px) or length_px <= 0:
        return None

    length_mm = length_px / px_per_mm if px_per_mm is not None and px_per_mm > 0 else None

    path_pixels = reconstruct_path(dist_map, p2)

    return {
        "found": True,
        "length_px": length_px,
        "length_mm": length_mm,
        "skeleton": selected_skel,
        "roi_skeleton": selected_skel,
        "count_points": int(np.count_nonzero(selected_skel)),
        "endpoint1_center": (cx1, cy1),
        "endpoint2_center": (cx2, cy2),
        "endpoint1_snapped": p1,
        "endpoint2_snapped": p2,
        "path_pixels": path_pixels,
        "confidence": avg_conf,
        "fix_roi_crop": fix_roi_crop,
        "yolo_endpoints": all_eps,
    }