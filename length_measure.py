import math

import cv2
import numpy as np
from skimage.morphology import skeletonize
from modules.wire_measure import clean_binary_mask, fill_holes, skeleton_endpoints, dijkstra_on_skeleton, OFFSETS_8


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

    skel = skeletonize(clean > 0)
    if np.count_nonzero(skel) == 0:
        return None

    junctions = skeleton_junctions(skel)

    if len(junctions) >= 2:
        best_pair = None
        best_d2 = -1.0
        for i in range(len(junctions)):
            y1, x1 = junctions[i]
            for j in range(i + 1, len(junctions)):
                y2, x2 = junctions[j]
                d2 = (y2 - y1) ** 2 + (x2 - x1) ** 2
                if d2 > best_d2:
                    best_d2 = d2
                    best_pair = (junctions[i], junctions[j])
    else:
        endpoints = skeleton_endpoints(skel)
        if len(endpoints) < 2:
            return None

        best_pair = None
        best_d2 = -1.0
        for i in range(len(endpoints)):
            y1, x1 = endpoints[i]
            for j in range(i + 1, len(endpoints)):
                y2, x2 = endpoints[j]
                d2 = (y2 - y1) ** 2 + (x2 - x1) ** 2
                if d2 > best_d2:
                    best_d2 = d2
                    best_pair = (endpoints[i], endpoints[j])

    if best_pair is None:
        return None

    p1, p2 = best_pair
    dist_map = dijkstra_on_skeleton(skel, p1)
    length_px = float(dist_map[p2[0], p2[1]])

    if not np.isfinite(length_px) or length_px <= 0:
        return None

    length_mm = length_px / px_per_mm if px_per_mm is not None and px_per_mm > 0 else None

    path_pixels = reconstruct_path(dist_map, p2)

    overlay = visualize_length_measurement(clean, skel, path_pixels)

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


def _dilate_clamp_regions(detections, image_shape, kernel_size=60):
    h, w = image_shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    for _, _, _, bbox in detections:
        bx1, by1, bx2, by2 = bbox
        bx1 = max(0, bx1)
        by1 = max(0, by1)
        bx2 = min(w - 1, bx2)
        by2 = min(h - 1, by2)
        cv2.rectangle(mask, (bx1, by1), (bx2, by2), 255, -1)
    if kernel_size > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        mask = cv2.dilate(mask, k, iterations=1)
    return mask


def _remove_clamps_from_mask(wire_mask, clamp_exclusion_mask, close_kernel=7):
    m = (wire_mask > 0).astype(np.uint8) * 255
    m[clamp_exclusion_mask > 0] = 0
    if close_kernel > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel, close_kernel))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    m = fill_holes(m)
    return m


def _skeleton_endpoint_pairs(skeleton, clamp_bboxes):
    """
    Tìm endpoint ở hai phía của clamp.

    Chỉ chọn cặp mà:
    - Cả hai endpoint nằm gần clamp.
    - Hai endpoint nằm tương đối ở hai phía khác nhau của clamp.
    - Hướng dây cục bộ ở hai đầu gần song song.
    - Hướng nối bridge phù hợp với tangent của hai đoạn dây.
    """
    endpts = skeleton_endpoints(skeleton)

    if len(endpts) < 2:
        return []

    pairs = []
    used_endpoints = set()

    for bbox in clamp_bboxes:
        bx1, by1, bx2, by2 = bbox
        cx = (bx1 + bx2) / 2.0
        cy = (by1 + by2) / 2.0

        bw = max(1.0, bx2 - bx1)
        bh = max(1.0, by2 - by1)
        diag = math.sqrt(bw * bw + bh * bh)

        # Không nên quá lớn, nếu lớn quá sẽ lôi endpoint ở nhánh khác vào.
        search_radius = max(25.0, min(60.0, 1.35 * diag))

        candidates = []

        for ey, ex in endpts:
            if (ey, ex) in used_endpoints:
                continue

            d = math.sqrt((ey - cy) ** 2 + (ex - cx) ** 2)

            if d > search_radius:
                continue

            ty, tx = _compute_tangent_at_endpoint(
                (ey, ex),
                skeleton,
                radius=14,
            )

            tangent_norm = math.sqrt(ty * ty + tx * tx)
            if tangent_norm < 1e-6:
                continue

            candidates.append({
                "point": (ey, ex),
                "distance": d,
                "tangent": (ty, tx),
            })

        if len(candidates) < 2:
            continue

        best_pair = None
        best_score = -float("inf")

        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                a = candidates[i]
                b = candidates[j]

                y1, x1 = a["point"]
                y2, x2 = b["point"]

                dy = y2 - y1
                dx = x2 - x1
                bridge_len = math.sqrt(dy * dy + dx * dx)

                if bridge_len < 8:
                    continue

                uy = dy / bridge_len
                ux = dx / bridge_len

                t1y, t1x = a["tangent"]
                t2y, t2x = b["tangent"]

                # Endpoint -> phần dây nhìn thấy.
                #
                # Ở p1, hướng bridge p1 -> p2 phải ngược tangent.
                # Ở p2, hướng bridge p1 -> p2 phải cùng tangent.
                align_1 = (-t1y) * uy + (-t1x) * ux
                align_2 = t2y * uy + t2x * ux

                # Hai đoạn dây hai bên clamp nên có tangent đối hướng:
                # ví dụ: endpoint trái đi vào dây về trái,
                # endpoint phải đi vào dây về phải.
                tangent_opposite = -(t1y * t2y + t1x * t2x)

                # Hai endpoint cần ở hai phía tương đối khác nhau của tâm clamp.
                v1y = y1 - cy
                v1x = x1 - cx
                v2y = y2 - cy
                v2x = x2 - cx

                n1 = math.sqrt(v1y * v1y + v1x * v1x)
                n2 = math.sqrt(v2y * v2y + v2x * v2x)

                if n1 < 1e-6 or n2 < 1e-6:
                    continue

                opposite_side = -(
                    (v1y / n1) * (v2y / n2)
                    + (v1x / n1) * (v2x / n2)
                )

                if align_1 < 0.05 or align_2 < 0.05:
                    continue

                if tangent_opposite < -0.30:
                    continue

                # Ưu tiên:
                # - tangent phù hợp bridge;
                # - endpoint ở hai phía clamp;
                # - endpoint gần clamp.
                score = (
                    5.0 * align_1
                    + 5.0 * align_2
                    + 3.0 * tangent_opposite
                    + 2.0 * opposite_side
                    - 0.025 * (a["distance"] + b["distance"])
                )

                if score > best_score:
                    best_score = score
                    best_pair = ((y1, x1), (y2, x2))

        if best_pair is not None:
            p1, p2 = best_pair
            used_endpoints.add(p1)
            used_endpoints.add(p2)
            pairs.append((p1, p2))

    return pairs

def _compute_tangent_at_endpoint(endpoint_yx, skeleton, radius=14):
    """
    Ước lượng hướng dây cục bộ tại endpoint.

    Không đi theo hàng xóm đầu tiên vì skeleton có thể có nhánh nhiễu.
    Thay vào đó, lấy pixel skeleton xa nhất trong vùng lân cận endpoint.
    """
    ey, ex = endpoint_yx
    h, w = skeleton.shape

    y1 = max(0, ey - radius)
    y2 = min(h, ey + radius + 1)
    x1 = max(0, ex - radius)
    x2 = min(w, ex + radius + 1)

    local = skeleton[y1:y2, x1:x2]
    ys, xs = np.where(local)

    if len(ys) < 2:
        return (0.0, 0.0)

    ys = ys + y1
    xs = xs + x1

    # Khoảng cách từ endpoint đến các điểm skeleton vùng lân cận.
    d2 = (ys - ey) ** 2 + (xs - ex) ** 2

    # Bỏ chính endpoint nếu nó có trong danh sách.
    valid = d2 > 4
    if not np.any(valid):
        return (0.0, 0.0)

    ys = ys[valid]
    xs = xs[valid]
    d2 = d2[valid]

    # Lấy điểm xa nhất: hướng từ endpoint đi vào phần dây nhìn thấy.
    idx = int(np.argmax(d2))

    ty = float(ys[idx] - ey)
    tx = float(xs[idx] - ex)

    norm = math.sqrt(ty * ty + tx * tx)
    if norm < 1e-6:
        return (0.0, 0.0)

    return (ty / norm, tx / norm)


def _fit_bridge_between(p1_yx, p2_yx, skeleton, n_samples=None):
    """
    Nối 2 endpoint skeleton bằng đường thẳng 8-connected.
    p1_yx, p2_yx có thứ tự (y, x).
    """
    y1, x1 = p1_yx
    y2, x2 = p2_yx

    bridge_mask = np.zeros(skeleton.shape, dtype=np.uint8)

    # OpenCV dùng tọa độ (x, y), không phải (y, x)
    cv2.line(
        bridge_mask,
        (int(x1), int(y1)),
        (int(x2), int(y2)),
        color=1,
        thickness=1,
        lineType=cv2.LINE_8,
    )

    ys, xs = np.where(bridge_mask > 0)
    return list(zip(ys.tolist(), xs.tolist()))


def _prune_branches_keep_main_path(skeleton_with_bridges):
    skel_bool = skeleton_with_bridges > 0
    endpts = skeleton_endpoints(skel_bool)

    if len(endpts) < 2:
        return None

    if len(endpts) > 4:
        best_d2 = -1
        best_pair = None
        for i in range(len(endpts)):
            y1, x1 = endpts[i]
            for j in range(i + 1, len(endpts)):
                y2, x2 = endpts[j]
                d2 = (y2 - y1)**2 + (x2 - x1)**2
                if d2 > best_d2:
                    best_d2 = d2
                    best_pair = (endpts[i], endpts[j])
        if best_pair:
            dist_map = dijkstra_on_skeleton(skel_bool, best_pair[0])
            path = reconstruct_path(dist_map, best_pair[1])
            if len(path) >= 5:
                return path

    best_path = None
    best_len = -1.0

    for i in range(len(endpts)):
        dist_map = dijkstra_on_skeleton(skel_bool, endpts[i])
        for j in range(i + 1, len(endpts)):
            d = dist_map[endpts[j][0], endpts[j][1]]
            if np.isfinite(d) and d > best_len:
                best_len = d
                path = reconstruct_path(dist_map, endpts[j])
                if len(path) >= 5:
                    best_path = path

    return best_path


def _project_clamp_onto_path(path_pixels, clamp_center_yx):
    cy, cx = clamp_center_yx
    best_idx = 0
    best_d2 = float("inf")
    for i, (py, px) in enumerate(path_pixels):
        d2 = (py - cy)**2 + (px - cx)**2
        if d2 < best_d2:
            best_d2 = d2
            best_idx = i

    arc_len = 0.0
    for i in range(1, best_idx + 1):
        dy = path_pixels[i][0] - path_pixels[i - 1][0]
        dx = path_pixels[i][1] - path_pixels[i - 1][1]
        arc_len += math.sqrt(dy * dy + dx * dx)

    return best_idx, arc_len


def measure_fixed_length(crop_image, crop_mask, px_per_mm, roi_def, fix_roi_crop, endpoint_model):
    h, w = crop_mask.shape[:2]
    class_id2 = roi_def.get("class_id2")
    conf = roi_def.get("confidence", 0.25)

    all_eps = _run_yolo_for_endpoint(endpoint_model, crop_image, class_id2, conf=conf)
    if len(all_eps) < 2:
        return None

    clamp_kernel = roi_def.get("clamp_dilation", 15)
    clamp_exclusion = _dilate_clamp_regions(all_eps, crop_mask.shape, kernel_size=clamp_kernel)

    wire_only_mask = _remove_clamps_from_mask(crop_mask, clamp_exclusion)

    cv2.imwrite(
    "debug_wire_only_mask.png",
    (wire_only_mask > 0).astype(np.uint8) * 255,
    )

    wire_skel = skeletonize(wire_only_mask > 0)
    if np.count_nonzero(wire_skel) < 5:
        return None

    cv2.imwrite(
        "debug_wire_skeleton.png",
        wire_skel.astype(np.uint8) * 255,
    )

    clamp_bboxes = [bb for (_, _, _, bb) in all_eps]
    endpoint_pairs = _skeleton_endpoint_pairs(wire_skel, clamp_bboxes)
    print("[DEBUG] YOLO clamps:", len(all_eps))
    print("[DEBUG] Skeleton pixels:", np.count_nonzero(wire_skel))
    print("[DEBUG] Endpoint pairs:", endpoint_pairs)
    print("[DEBUG] Number of pairs:", len(endpoint_pairs))
    
    if len(endpoint_pairs) == 0:
        print("[DEBUG] Không tìm được endpoint pair -> measure_fixed_length trả về None")
        return None

    skeleton_with_bridges = wire_skel.copy().astype(np.uint8)
    all_bridge_pixels = []
    for p1, p2 in endpoint_pairs:
        bridge = _fit_bridge_between(p1, p2, wire_skel)
        all_bridge_pixels.extend(bridge)
        for y, x in bridge:
            if 0 <= y < h and 0 <= x < w:
                skeleton_with_bridges[y, x] = 1

    main_path = _prune_branches_keep_main_path(skeleton_with_bridges)
    if main_path is None or len(main_path) < 5:
        return None

    clamp_projections = []
    for cx, cy, cconf, bbox in all_eps:
        idx, arc_len = _project_clamp_onto_path(main_path, (cy, cx))
        clamp_projections.append({"center": (cx, cy), "path_index": idx, "arc_length": arc_len})

    clamp_projections.sort(key=lambda c: c["arc_length"])
    length_px = clamp_projections[-1]["arc_length"] - clamp_projections[0]["arc_length"]
    length_mm = length_px / px_per_mm if px_per_mm is not None and px_per_mm > 0 else None

    return {
        "found": True,
        "length_px": length_px,
        "length_mm": length_mm,
        "skeleton": skeleton_with_bridges,
        "clean_skeleton": wire_skel,
        "wire_only_mask": wire_only_mask,
        "clamp_exclusion_mask": clamp_exclusion,
        "main_path": main_path,
        "clamp_projections": clamp_projections,
        "endpoint_pairs": endpoint_pairs,
        "bridge_pixels": all_bridge_pixels,
        "yolo_endpoints": all_eps,
        "fix_roi_crop": fix_roi_crop,
    }