import argparse
import csv
import os
import sys
import time
from datetime import datetime

import cv2

from modules.csv_loader import load_product_csv
from modules.camera_selector import get_used_cameras
from modules.roi_manager import prepare_roi_data
from modules.model_manager import get_model
from modules.detector import detect_object
from modules.comparator import compare_detection, compare_angle, is_center_inside_roi
from modules.wire_measure import (
    detect_aruco_scale, measure_wire_from_crop, measure_thickness_in_roi,
)
from modules.segmentation import (
    segment_black_wires_white_bg, load_params_json,
    measure_thickness as seg_measure_thickness,
)
from modules.length_measure import measure_length_from_mask, measure_fixed_length
from modules.result_manager import build_signal_summary

DEFAULT_SEG_PARAMS = "config/seg_params.json"

CSV_COLUMNS = [
    "image_file", "roi_id", "camera", "model_name", "class_name", "check_mode",
    "pass", "reason",
    "num_detections", "best_conf",
    "best_bbox_x1", "best_bbox_y1", "best_bbox_x2", "best_bbox_y2",
    "median_width_mm", "mean_width_mm",
    "median_thickness_mm", "mean_thickness_mm", "min_thickness_mm", "max_thickness_mm",
    "length_mm", "length_px",
    "px_per_mm",
]


def _match_camera_in_filename(filename, used_cameras):
    filename_lower = filename.lower()
    for cam in used_cameras:
        if cam.lower() in filename_lower:
            return cam
    return None


def _discover_images(image_folder, used_cameras, camera_filter=None):
    extensions = (".jpg", ".jpeg", ".png", ".bmp")
    all_files = []
    for fname in os.listdir(image_folder):
        if fname.lower().endswith(extensions):
            all_files.append(fname)
    all_files.sort()

    image_assignments = []
    for fname in all_files:
        full_path = os.path.join(image_folder, fname)
        if camera_filter:
            cam = camera_filter
        else:
            cam = _match_camera_in_filename(fname, used_cameras)
            if cam is None and len(used_cameras) == 1:
                cam = used_cameras[0]
        image_assignments.append((fname, full_path, cam))

    return image_assignments


def _extract_measurements(roi_result, check_mode, measurement_result, thickness_result, length_result, fixed_result, px_per_mm):
    row = {}
    if check_mode == "measure_width" and measurement_result:
        meas = measurement_result.get("measurement")
        if meas:
            row["median_width_mm"] = measurement_result.get("median_width_mm")
            row["mean_width_mm"] = measurement_result.get("mean_width_mm")
        if px_per_mm is not None:
            row["px_per_mm"] = px_per_mm
    elif check_mode == "measure_thickness" and thickness_result:
        row["median_thickness_mm"] = thickness_result.get("median_thickness_mm")
        row["mean_thickness_mm"] = thickness_result.get("mean_thickness_mm")
        row["min_thickness_mm"] = thickness_result.get("min_thickness_mm")
        row["max_thickness_mm"] = thickness_result.get("max_thickness_mm")
        if px_per_mm is not None:
            row["px_per_mm"] = px_per_mm
    elif check_mode == "measure_length" and length_result:
        row["length_mm"] = length_result.get("length_mm")
        row["length_px"] = length_result.get("length_px")
        if px_per_mm is not None:
            row["px_per_mm"] = px_per_mm
    elif check_mode == "fixed_length" and fixed_result:
        row["length_mm"] = fixed_result.get("length_mm")
        row["length_px"] = fixed_result.get("length_px")
        if px_per_mm is not None:
            row["px_per_mm"] = px_per_mm
    return row


def run_single_image(image_path, image_fname, camera, roi_rules):
    image = cv2.imread(image_path)
    if image is None:
        return [], []

    cam_rules = [r for r in roi_rules if r["camera"] == camera]
    if not cam_rules:
        return [], []

    aruco_info = None
    measure_rules = [r for r in cam_rules if r.get("check_mode") == "measure_width"]
    for mr in measure_rules:
        marker_size = mr.get("aruco_marker_size_mm")
        if marker_size is not None and marker_size > 0:
            aruco_info = detect_aruco_scale(
                image=image,
                marker_size_mm=marker_size,
                dict_name=mr.get("aruco_dict", "DICT_4X4_50"),
                marker_id=mr.get("aruco_id"),
            )
            if aruco_info is not None:
                break
            if mr.get("require_aruco"):
                aruco_info = None
                break
            aruco_info = None
            break

    rows = []
    gui_items = []
    for rule in cam_rules:
        try:
            roi_data = prepare_roi_data(image, rule)
            detect_roi = rule["detect_roi"]
            roi_offset = (detect_roi[0], detect_roi[1])
            check_mode = rule.get("check_mode", "compare")
            angle_info = {}
            detect_result = None
            px_per_mm = None
            measurement_result = None
            thickness_result = None
            length_result = None
            fixed_result = None
            fix_roi_crop = None
            roi_aruco = None
            dist = None
            skeleton = None
            roi_skeleton = None

            if check_mode == "measure_width":
                if aruco_info is None and not rule.get("require_aruco", False):
                    csv_px_per_mm = rule.get("px_per_mm")
                    if csv_px_per_mm is not None:
                        aruco_info = {"px_per_mm": csv_px_per_mm, "mm_per_px": 1.0 / csv_px_per_mm}

                px_per_mm = aruco_info["px_per_mm"] if aruco_info else None
                seg_model = get_model(rule["model_name"])
                measurement_result = measure_wire_from_crop(
                    seg_model, roi_data["detect_image"], rule, aruco_info,
                )
                px_per_mm = aruco_info["px_per_mm"] if aruco_info else None

                if not measurement_result["found"]:
                    passed = False
                    reason = "NOT_FOUND"
                elif measurement_result["measurement"] is None:
                    passed = False
                    reason = "MEASUREMENT_FAILED"
                else:
                    median_mm = measurement_result["median_width_mm"]
                    if median_mm is not None:
                        min_mm = rule.get("width_min_mm")
                        max_mm = rule.get("width_max_mm")
                        if min_mm is not None and median_mm < min_mm:
                            passed = False
                            reason = f"WIDTH_NG({median_mm:.3f}mm<{min_mm:.3f}mm)"
                        elif max_mm is not None and median_mm > max_mm:
                            passed = False
                            reason = f"WIDTH_NG({median_mm:.3f}mm>{max_mm:.3f}mm)"
                        else:
                            passed = True
                            reason = f"WIDTH_OK({median_mm:.3f}mm)"
                    else:
                        median_px = measurement_result["measurement"]["median_px"]
                        passed = True
                        reason = f"WIDTH_OK({median_px:.2f}px)"

            elif check_mode == "measure_thickness":
                marker_size = rule.get("aruco_marker_size_mm")
                if marker_size is not None and marker_size > 0:
                    roi_aruco = detect_aruco_scale(
                        image=roi_data["detect_image"],
                        marker_size_mm=marker_size,
                        dict_name=rule.get("aruco_dict", "DICT_4X4_50"),
                        marker_id=rule.get("aruco_id"),
                    )
                else:
                    roi_aruco = None

                if roi_aruco is not None:
                    px_per_mm = roi_aruco["px_per_mm"]
                else:
                    px_per_mm = None
                    if not rule.get("require_aruco", False):
                        csv_px_per_mm = rule.get("px_per_mm")
                        if csv_px_per_mm is not None:
                            px_per_mm = csv_px_per_mm

                seg_params_path = rule.get("seg_params_json")
                if not seg_params_path:
                    seg_params_path = DEFAULT_SEG_PARAMS
                seg_params = load_params_json(seg_params_path)

                crop_mask = segment_black_wires_white_bg(roi_data["detect_image"], params=seg_params)

                fix_x1 = rule.get("fix_x1")
                fix_y1 = rule.get("fix_y1")
                fix_x2 = rule.get("fix_x2")
                fix_y2 = rule.get("fix_y2")
                if all(v is not None for v in [fix_x1, fix_y1, fix_x2, fix_y2]):
                    crop_h, crop_w = crop_mask.shape[:2]
                    fx1_c = max(0, fix_x1 - roi_offset[0])
                    fy1_c = max(0, fix_y1 - roi_offset[1])
                    fx2_c = min(crop_w, fix_x2 - roi_offset[0])
                    fy2_c = min(crop_h, fix_y2 - roi_offset[1])
                    if fx2_c > fx1_c and fy2_c > fy1_c:
                        fix_roi_crop = (fx1_c, fy1_c, fx2_c, fy2_c)
                        thickness_result, dist, skeleton, roi_skeleton = measure_thickness_in_roi(
                            crop_mask, fix_roi_crop, px_per_mm=px_per_mm
                        )
                    else:
                        thickness_result, dist, skeleton = seg_measure_thickness(
                            crop_mask, px_per_mm=px_per_mm
                        )
                        roi_skeleton = None
                else:
                    thickness_result, dist, skeleton = seg_measure_thickness(
                        crop_mask, px_per_mm=px_per_mm
                    )
                    roi_skeleton = None

                if thickness_result is None or thickness_result.get("median_thickness_mm") is None:
                    passed = False
                    reason = "THICKNESS_MEASUREMENT_FAILED"
                else:
                    median_mm = thickness_result["median_thickness_mm"]
                    min_mm = rule.get("width_min_mm")
                    max_mm = rule.get("width_max_mm")
                    if min_mm is not None and median_mm < min_mm:
                        passed = False
                        reason = f"THICKNESS_NG({median_mm:.3f}mm<{min_mm:.3f}mm)"
                    elif max_mm is not None and median_mm > max_mm:
                        passed = False
                        reason = f"THICKNESS_NG({median_mm:.3f}mm>{max_mm:.3f}mm)"
                    else:
                        passed = True
                        reason = f"THICKNESS_OK({median_mm:.3f}mm)"

            elif check_mode == "measure_length":
                if aruco_info is None and not rule.get("require_aruco", False):
                    csv_px_per_mm = rule.get("px_per_mm")
                    if csv_px_per_mm is not None:
                        aruco_info = {"px_per_mm": csv_px_per_mm, "mm_per_px": 1.0 / csv_px_per_mm}

                seg_model = get_model(rule["model_name"])
                measurement_result = measure_wire_from_crop(
                    seg_model, roi_data["detect_image"], rule, aruco_info,
                )

                if not measurement_result["found"] or measurement_result["measurement"] is None:
                    passed = False
                    reason = "NOT_FOUND"
                else:
                    clean_mask = measurement_result["measurement"]["clean_mask"]
                    px_per_mm = aruco_info["px_per_mm"] if aruco_info else None
                    length_result = measure_length_from_mask(clean_mask, px_per_mm=px_per_mm)

                    if length_result is None:
                        passed = False
                        reason = "LENGTH_MEASUREMENT_FAILED"
                    else:
                        length_mm = length_result["length_mm"]
                        min_mm = rule.get("length_min_mm")
                        max_mm = rule.get("length_max_mm")
                        if length_mm is not None:
                            if min_mm is not None and length_mm < min_mm:
                                passed = False
                                reason = f"LENGTH_NG({length_mm:.3f}mm<{min_mm:.3f}mm)"
                            elif max_mm is not None and length_mm > max_mm:
                                passed = False
                                reason = f"LENGTH_NG({length_mm:.3f}mm>{max_mm:.3f}mm)"
                            else:
                                passed = True
                                reason = f"LENGTH_OK({length_mm:.3f}mm)"
                        else:
                            passed = True
                            reason = f"LENGTH_OK({length_result['length_px']:.2f}px)"

            elif check_mode == "fixed_length":
                marker_size = rule.get("aruco_marker_size_mm")
                if marker_size is not None and marker_size > 0:
                    roi_aruco = detect_aruco_scale(
                        image=roi_data["detect_image"],
                        marker_size_mm=marker_size,
                        dict_name=rule.get("aruco_dict", "DICT_4X4_50"),
                        marker_id=rule.get("aruco_id"),
                    )
                else:
                    roi_aruco = None

                if roi_aruco is not None:
                    px_per_mm = roi_aruco["px_per_mm"]
                else:
                    px_per_mm = None
                    if not rule.get("require_aruco", False):
                        csv_px_per_mm = rule.get("px_per_mm")
                        if csv_px_per_mm is not None:
                            px_per_mm = csv_px_per_mm

                seg_params_path = rule.get("seg_params_json")
                if not seg_params_path:
                    seg_params_path = DEFAULT_SEG_PARAMS
                seg_params = load_params_json(seg_params_path)

                crop_mask = segment_black_wires_white_bg(roi_data["detect_image"], params=seg_params)

                fix_x1 = rule.get("fix_x1")
                fix_y1 = rule.get("fix_y1")
                fix_x2 = rule.get("fix_x2")
                fix_y2 = rule.get("fix_y2")

                if all(v is not None for v in [fix_x1, fix_y1, fix_x2, fix_y2]):
                    crop_h, crop_w = crop_mask.shape[:2]
                    fx1_c = max(0, fix_x1 - roi_offset[0])
                    fy1_c = max(0, fix_y1 - roi_offset[1])
                    fx2_c = min(crop_w, fix_x2 - roi_offset[0])
                    fy2_c = min(crop_h, fix_y2 - roi_offset[1])
                    if fx2_c > fx1_c and fy2_c > fy1_c:
                        fix_roi_crop = (fx1_c, fy1_c, fx2_c, fy2_c)
                    else:
                        fix_roi_crop = (0, 0, crop_w, crop_h)
                else:
                    fix_roi_crop = (0, 0, crop_mask.shape[1], crop_mask.shape[0])

                model_path2 = rule.get("model_path2")
                if model_path2:
                    endpoint_model = get_model(model_path2)
                else:
                    endpoint_model = get_model(rule["model_name"])

                fixed_result = measure_fixed_length(
                    roi_data["detect_image"], crop_mask, px_per_mm, rule, fix_roi_crop, endpoint_model,
                )

                if fixed_result is None:
                    passed = False
                    reason = "FIXED_LENGTH_FAILED"
                else:
                    yolo_eps = fixed_result.get("yolo_endpoints", [])
                    if yolo_eps:
                        detect_result = {
                            "found": True,
                            "detections": [
                                {
                                    "bbox": (
                                        bx1 + roi_offset[0], by1 + roi_offset[1],
                                        bx2 + roi_offset[0], by2 + roi_offset[1],
                                    ),
                                    "confidence": conf,
                                    "keypoints": None,
                                }
                                for (_, _, conf, (bx1, by1, bx2, by2)) in yolo_eps
                            ],
                        }

                    length_mm = fixed_result["length_mm"]
                    min_mm = rule.get("length_min_mm")
                    max_mm = rule.get("length_max_mm")
                    if length_mm is not None:
                        if min_mm is not None and length_mm < min_mm:
                            passed = False
                            reason = f"FIXED_LENGTH_NG({length_mm:.3f}mm<{min_mm:.3f}mm)"
                        elif max_mm is not None and length_mm > max_mm:
                            passed = False
                            reason = f"FIXED_LENGTH_NG({length_mm:.3f}mm>{max_mm:.3f}mm)"
                        else:
                            passed = True
                            reason = f"FIXED_LENGTH_OK({length_mm:.3f}mm)"
                    else:
                        passed = True
                        reason = f"FIXED_LENGTH_OK({fixed_result['length_px']:.2f}px)"

            elif check_mode in ("compare", "count", "forbidden"):
                model = get_model(rule["model_name"])
                detect_result = detect_object(
                    model, roi_data["detect_image"],
                    rule["class_id"], rule["confidence"],
                    roi_offset=roi_offset,
                )

                bbox_area_min_mm2 = rule.get("bbox_area_min_mm2")
                bbox_area_max_mm2 = rule.get("bbox_area_max_mm2")
                bbox_area_px_per_mm = None
                if bbox_area_min_mm2 is not None or bbox_area_max_mm2 is not None:
                    marker_size = rule.get("aruco_marker_size_mm")
                    if marker_size and marker_size > 0:
                        roi_aruco = detect_aruco_scale(
                            image=image,
                            marker_size_mm=marker_size,
                            dict_name=rule.get("aruco_dict", "DICT_4X4_50"),
                            marker_id=rule.get("aruco_id"),
                        )
                        if roi_aruco is not None:
                            bbox_area_px_per_mm = roi_aruco["px_per_mm"]
                        else:
                            csv_px_per_mm = rule.get("px_per_mm")
                            if csv_px_per_mm and not rule.get("require_aruco", False):
                                bbox_area_px_per_mm = csv_px_per_mm
                    else:
                        csv_px_per_mm = rule.get("px_per_mm")
                        if csv_px_per_mm:
                            bbox_area_px_per_mm = csv_px_per_mm

                def bbox_area_mm2(bbox, ppm):
                    w = bbox[2] - bbox[0]
                    h = bbox[3] - bbox[1]
                    area_px = w * h
                    if ppm and ppm > 0:
                        return area_px / (ppm * ppm)
                    return None

            else:
                passed = False
                reason = f"UNKNOWN_MODE({check_mode})"
                detect_result = None

            if check_mode == "count":
                detections = detect_result.get("detections", [])
                valid_detections = [
                    det for det in detections
                    if is_center_inside_roi(det["bbox"], rule["compare_roi"])
                ]
                detected_count = len(valid_detections)
                min_count = rule.get("min_count")
                max_count = rule.get("max_count")
                required_min = min_count if min_count is not None else 1

                if max_count is None:
                    passed = detected_count >= required_min
                    reason = (
                        f"COUNT_OK({detected_count}>={required_min})"
                        if passed else f"COUNT_NG({detected_count}<{required_min})"
                    )
                else:
                    passed = required_min <= detected_count <= max_count
                    reason = (
                        f"COUNT_OK({detected_count}/{required_min}-{max_count})"
                        if passed else f"COUNT_NG({detected_count}/{required_min}-{max_count})"
                    )

                if passed and bbox_area_px_per_mm is not None and (bbox_area_min_mm2 is not None or bbox_area_max_mm2 is not None):
                    for det in valid_detections:
                        area_mm2 = bbox_area_mm2(det["bbox"], bbox_area_px_per_mm)
                        if area_mm2 is None:
                            passed = False
                            reason = "BBOX_AREA_NO_SCALE"
                            break
                        if bbox_area_min_mm2 is not None and area_mm2 < bbox_area_min_mm2:
                            passed = False
                            reason = f"BBOX_AREA_NG({area_mm2:.2f}mm2<{bbox_area_min_mm2:.2f}mm2)"
                            break
                        if bbox_area_max_mm2 is not None and area_mm2 > bbox_area_max_mm2:
                            passed = False
                            reason = f"BBOX_AREA_NG({area_mm2:.2f}mm2>{bbox_area_max_mm2:.2f}mm2)"
                            break
                    if passed:
                        reason += ",BBOX_AREA_OK"

            elif check_mode == "forbidden":
                detections = detect_result.get("detections", [])
                valid_detections = [
                    det for det in detections
                    if is_center_inside_roi(det["bbox"], rule["compare_roi"])
                ]
                detected_count = len(valid_detections)

                if detected_count == 0:
                    passed = True
                    reason = "FORBIDDEN_OK(no_object)"
                else:
                    passed = False
                    reason = f"FORBIDDEN_NG({detected_count}_found)"

                if passed and bbox_area_px_per_mm is not None and (bbox_area_min_mm2 is not None or bbox_area_max_mm2 is not None):
                    for det in valid_detections:
                        area_mm2 = bbox_area_mm2(det["bbox"], bbox_area_px_per_mm)
                        if area_mm2 is None:
                            passed = False
                            reason = "BBOX_AREA_NO_SCALE"
                            break
                        if bbox_area_min_mm2 is not None and area_mm2 < bbox_area_min_mm2:
                            passed = False
                            reason = f"BBOX_AREA_NG({area_mm2:.2f}mm2<{bbox_area_min_mm2:.2f}mm2)"
                            break
                        if bbox_area_max_mm2 is not None and area_mm2 > bbox_area_max_mm2:
                            passed = False
                            reason = f"BBOX_AREA_NG({area_mm2:.2f}mm2>{bbox_area_max_mm2:.2f}mm2)"
                            break
                    if passed:
                        reason += ",BBOX_AREA_OK"

            elif check_mode == "compare":
                passed, reason = compare_detection(detect_result, rule["compare_roi"])

                if rule.get("keypoint_idx_1") is not None:
                    if detect_result.get("found"):
                        angle_passed, angle_reason, angle_info = compare_angle(
                            detect_result,
                            rule["keypoint_idx_1"],
                            rule["keypoint_idx_2"],
                            rule["expected_angle"],
                            rule["angle_tolerance"],
                        )
                        if passed and not angle_passed:
                            passed = False
                            reason = angle_reason

                if passed and (bbox_area_min_mm2 is not None or bbox_area_max_mm2 is not None):
                    if detect_result.get("found") and bbox_area_px_per_mm is not None:
                        dets = detect_result.get("detections", [])
                        best_det = max(dets, key=lambda d: d.get("confidence", 0.0))
                        area_mm2 = bbox_area_mm2(best_det["bbox"], bbox_area_px_per_mm)
                        if area_mm2 is None:
                            passed = False
                            reason = "BBOX_AREA_NO_SCALE"
                        elif bbox_area_min_mm2 is not None and area_mm2 < bbox_area_min_mm2:
                            passed = False
                            reason = f"BBOX_AREA_NG({area_mm2:.2f}mm2<{bbox_area_min_mm2:.2f}mm2)"
                        elif bbox_area_max_mm2 is not None and area_mm2 > bbox_area_max_mm2:
                            passed = False
                            reason = f"BBOX_AREA_NG({area_mm2:.2f}mm2>{bbox_area_max_mm2:.2f}mm2)"
                        else:
                            reason += ",BBOX_AREA_OK"

            num_detections = 0
            best_conf = None
            best_bbox = None
            if detect_result and detect_result.get("found"):
                detections = detect_result.get("detections", [])
                if detections:
                    num_detections = len(detections)
                    best_det = max(detections, key=lambda d: d.get("confidence", 0.0))
                    best_conf = best_det.get("confidence")
                    best_bbox = best_det.get("bbox")

            meas_row = _extract_measurements(
                {}, check_mode, measurement_result, thickness_result, length_result, fixed_result, px_per_mm,
            )

            row = {
                "image_file": image_fname,
                "roi_id": rule["roi_id"],
                "camera": camera,
                "model_name": rule["model_name"],
                "class_name": rule["class_name"],
                "check_mode": check_mode,
                "pass": "OK" if passed else "NG",
                "reason": reason,
                "num_detections": num_detections,
                "best_conf": best_conf,
                "best_bbox_x1": best_bbox[0] if best_bbox else None,
                "best_bbox_y1": best_bbox[1] if best_bbox else None,
                "best_bbox_x2": best_bbox[2] if best_bbox else None,
                "best_bbox_y2": best_bbox[3] if best_bbox else None,
            }
            row.update(meas_row)
            rows.append(row)

            gui_item = {
                "roi_id": rule["roi_id"],
                "camera": camera,
                "crop_image": roi_data["detect_image"],
                "passed": passed,
                "reason": reason,
                "detect_result": detect_result if detect_result is not None else {"found": False, "detections": []},
                "detect_roi": rule["detect_roi"],
                "compare_roi": rule["compare_roi"],
                "angle_info": angle_info,
                "check_mode": check_mode,
            }

            if check_mode == "measure_width" and measurement_result:
                gui_item["measurement_result"] = measurement_result

            if check_mode == "measure_length" and length_result:
                gui_item["length_result"] = length_result

            if check_mode == "fixed_length":
                gui_item["fix_roi_crop"] = fix_roi_crop
                gui_item["roi_aruco"] = roi_aruco
                if fixed_result is not None:
                    gui_item["length_result"] = fixed_result

            if check_mode == "measure_thickness":
                gui_item["thickness_result"] = thickness_result
                gui_item["thickness_vis"] = {
                    "skeleton": skeleton,
                    "roi_skeleton": roi_skeleton,
                    "dist": dist,
                    "fix_roi_crop": fix_roi_crop,
                    "roi_aruco": roi_aruco,
                }

            gui_items.append(gui_item)

        except Exception as e:
            rows.append({
                "image_file": image_fname,
                "roi_id": rule.get("roi_id", "?"),
                "camera": camera,
                "model_name": rule.get("model_name", ""),
                "class_name": rule.get("class_name", ""),
                "check_mode": rule.get("check_mode", "?"),
                "pass": "NG",
                "reason": f"ERROR: {str(e)}",
                "num_detections": 0,
                "best_conf": None,
                "best_bbox_x1": None, "best_bbox_y1": None,
                "best_bbox_x2": None, "best_bbox_y2": None,
            })
            gui_items.append({
                "roi_id": rule.get("roi_id", "?"),
                "camera": camera,
                "crop_image": None,
                "passed": False,
                "reason": f"ERROR: {str(e)}",
                "detect_result": {"found": False, "detections": []},
                "detect_roi": rule.get("detect_roi", (0, 0, 0, 0)),
                "compare_roi": rule.get("compare_roi", (0, 0, 0, 0)),
                "angle_info": {},
                "check_mode": rule.get("check_mode", "?"),
            })

    return rows, gui_items


def print_summary(image_fname, rows):
    ok_count = sum(1 for r in rows if r["pass"] == "OK")
    ng_count = sum(1 for r in rows if r["pass"] == "NG")
    print(f"  {image_fname}: {len(rows)} ROIs, {ok_count} OK, {ng_count} NG")
    for r in rows:
        meas_parts = []
        if r.get("median_width_mm") is not None:
            meas_parts.append(f"width={r['median_width_mm']:.3f}mm")
        if r.get("median_thickness_mm") is not None:
            meas_parts.append(f"thick={r['median_thickness_mm']:.3f}mm")
        if r.get("length_mm") is not None:
            meas_parts.append(f"len={r['length_mm']:.3f}mm")
        meas_str = " | " + ", ".join(meas_parts) if meas_parts else ""
        print(f"    {'[OK]' if r['pass']=='OK' else '[NG]'} {r['roi_id']} ({r['camera']}): {r['reason']}{meas_str}")


def save_annotated_image(output_dir, image_fname, gui_items):
    if not gui_items:
        return
    from modules.result_visualizer import save_batch_result
    fname_no_ext = os.path.splitext(image_fname)[0]
    out_path = os.path.join(output_dir, f"{fname_no_ext}_annotated.jpg")
    os.makedirs(output_dir, exist_ok=True)
    batch_info = {"batch_num": 0}
    all_ok = all(item["passed"] for item in gui_items)
    save_batch_result(gui_items, "OK" if all_ok else "NG", batch_info, out_path)


def main():
    parser = argparse.ArgumentParser(description="Batch detect images from folder using product config CSV")
    parser.add_argument("product_code", nargs="?", help="Product code (name of CSV in config/products/)")
    parser.add_argument("image_folder", nargs="?", help="Folder containing images to process")
    parser.add_argument("--output", "-o", default=None, help="Output CSV path (default: batch_results_{code}_{timestamp}.csv)")
    parser.add_argument("--camera", "-c", default=None, help="Force all images to use this camera name")
    parser.add_argument("--save-annotated", "-s", action="store_true", help="Save annotated result images to output/batch_annotated/")
    parser.add_argument("--cli", action="store_true", help="Run in CLI mode instead of GUI")
    args = parser.parse_args()

    if not args.cli and (args.product_code is None or args.image_folder is None):
        from batch_gui import main as gui_main
        gui_main()
        return

    csv_path = f"config/products/{args.product_code}.csv"
    print(f"[LOAD] Product CSV: {csv_path}")
    roi_rules = load_product_csv(csv_path)
    used_cameras = get_used_cameras(roi_rules)
    print(f"[LOAD] {len(roi_rules)} ROI rules, cameras: {used_cameras}")

    image_assignments = _discover_images(args.image_folder, used_cameras, args.camera)
    unmatched = [ia for ia in image_assignments if ia[2] is None]
    matched = [ia for ia in image_assignments if ia[2] is not None]
    if unmatched:
        print(f"[SKIP] {len(unmatched)} images with no camera match:")
        for fname, _, _ in unmatched:
            print(f"       {fname}")
    print(f"[IMAGES] {len(matched)} images to process")

    if not matched:
        print("[DONE] No images to process.")
        return

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_csv = args.output or f"batch_results_{args.product_code}_{timestamp}.csv"

    all_rows = []
    total_start = time.time()

    for idx, (fname, full_path, cam) in enumerate(matched, start=1):
        print(f"\n[{idx}/{len(matched)}] Processing {fname} -> {cam}")
        rows, gui_items = run_single_image(full_path, fname, cam, roi_rules)
        print_summary(fname, rows)
        all_rows.extend(rows)

        if args.save_annotated and gui_items:
            save_annotated_image("output/batch_annotated", fname, gui_items)

    total_elapsed = time.time() - total_start

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\n{'='*70}")
    total_ok = sum(1 for r in all_rows if r["pass"] == "OK")
    total_ng = sum(1 for r in all_rows if r["pass"] == "NG")
    print(f"SUMMARY: {len(all_rows)} ROI results, {total_ok} OK, {total_ng} NG")
    print(f"Total time: {total_elapsed:.2f}s ({total_elapsed/len(matched):.2f}s per image)" if matched else "")
    print(f"Output CSV: {os.path.abspath(output_csv)}")


if __name__ == "__main__":
    main()