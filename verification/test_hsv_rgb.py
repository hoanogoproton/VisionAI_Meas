"""Offline regressions. No Qt/YOLO imports: real processing functions are AST-loaded."""
import ast
import csv
import importlib.util
import json
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.segmentation import (
    DEFAULT_PARAMS, load_params_json, load_rule_seg_params, measure_thickness,
    resolve_params_path, segment_objects, segment_black_wires_white_bg,
    validate_seg_params,
)
from modules.csv_loader import load_product_csv
from modules.roi_manager import prepare_roi_data
from modules.wire_measure import measure_thickness_in_roi

IMAGE = ROOT / "verification/image1.png"


def color_params(*patterns):
    p = deepcopy(DEFAULT_PARAMS)
    p.update(segmentation_mode="color", blur_r=0, open_r=0, close_r=0,
             use_fill_holes=0, min_area=0, min_len=0, min_ratio_x10=0,
             color_patterns=list(patterns))
    return p


def pattern(mode, lower, upper, enabled=True, hue_scale=255):
    return dict(mode=mode, lower=lower, upper=upper, enabled=enabled, hue_scale=hue_scale)



def sampled_recipe(tmp_path):
    """Build a test recipe from a drawn sample, not a fixed color preset."""
    from modules.color_sampling import estimate_color_range
    image = cv2.imread(str(IMAGE))
    processed = cv2.GaussianBlur(image, (3, 3), 0)
    lower, upper = estimate_color_range(processed[132:205, 290:350], tolerance=25)
    p = deepcopy(DEFAULT_PARAMS)
    p.update(segmentation_mode="color", blur_r=1, open_r=1, close_r=2,
             close_iter=1, min_area=100, min_len=20, min_ratio_x10=10,
             color_patterns=[pattern("HSV", lower, upper)])
    path = tmp_path / "sampled_region.json"
    path.write_text(json.dumps(p), encoding="utf-8")
    return path


def load_functions(filename, names, env):
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    selected = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(selected) == len(names)
    exec(compile(ast.Module(body=selected, type_ignores=[]), filename, "exec"), env)
    return env


def real_flows():
    env = dict(cv2=cv2, prepare_roi_data=prepare_roi_data,
               load_rule_seg_params=load_rule_seg_params, segment_objects=segment_objects,
               seg_measure_thickness=measure_thickness,
               measure_thickness_in_roi=measure_thickness_in_roi,
               cfg={}, DEFAULT_SEG_PARAMS=None, log_message=lambda *_: None)
    load_functions("main.py", {"run_detection_for_cam"}, env)
    load_functions("batch_detect.py", {"run_single_image", "_extract_measurements"}, env)
    return env


def rule_for(path, **updates):
    rule = dict(roi_id="blue", camera="CAM1", model_name="", class_name="wire",
                class_id=0, check_mode="measure_thickness",
                detect_roi=(0, 0, 615, 424), compare_roi=(0, 0, 615, 424),
                require_aruco=False, px_per_mm=10.0, width_min_mm=0, width_max_mm=100,
                seg_params_json=str(path))
    rule.update(updates)
    return rule


def test_rgb_is_rgb_not_bgr():
    pixels = np.uint8([[[0, 0, 255], [255, 0, 0], [0, 255, 0]]])
    mask = segment_objects(pixels, color_params(pattern("RGB", [240, 0, 0], [255, 10, 10])))
    assert mask.tolist() == [[255, 0, 0]]


@pytest.mark.parametrize("scale", [179, 255])
def test_hsv_blue_rejects_green(scale):
    hsv = np.uint8([[[110, 180, 200], [60, 180, 200], [0, 0, 255]]])
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    lo, hi = int(100 * scale / 179), int(120 * scale / 179)
    mask = segment_objects(image, color_params(pattern("HSV", [lo, 100, 100], [hi, 255, 255], hue_scale=scale)))
    assert mask.tolist() == [[255, 0, 0]]


@pytest.mark.parametrize("scale", [179, 255])
def test_hue_wrap_red(scale):
    hsv = np.uint8([[[0, 255, 255], [179, 255, 255], [90, 255, 255]]])
    image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    lo, hi = (170, 10) if scale == 179 else (240, 15)
    mask = segment_objects(image, color_params(pattern("HSV", [lo, 200, 200], [hi, 255, 255], hue_scale=scale)))
    assert mask.tolist() == [[255, 255, 0]]


def test_mixed_patterns_or_and_disabled():
    image = np.uint8([[[255, 0, 0], [0, 255, 255], [0, 255, 0]]])
    blue = pattern("RGB", [0, 0, 240], [10, 10, 255])
    yellow = pattern("HSV", [35, 200, 200], [50, 255, 255])
    green_disabled = pattern("RGB", [0, 240, 0], [10, 255, 10], False)
    assert segment_objects(image, color_params(blue, yellow, green_disabled)).tolist() == [[255, 255, 0]]


def test_bounds_inclusive():
    image = np.uint8([[[10, 20, 30], [9, 20, 30]]])
    assert segment_objects(image, color_params(pattern("RGB", [30, 20, 10], [30, 20, 10]))).tolist() == [[255, 0]]


@pytest.mark.parametrize("bad", [
    dict(segmentation_mode="nonsense"),
    dict(segmentation_mode="color", color_patterns=[]),
    dict(segmentation_mode="color", color_patterns="bad"),
    dict(segmentation_mode="color", color_patterns=[pattern("LAB", [0, 0, 0], [255, 255, 255])]),
    dict(segmentation_mode="color", color_patterns=[pattern("RGB", [200, 0, 0], [100, 255, 255])]),
    dict(segmentation_mode="color", color_patterns=[pattern("HSV", [0, 200, 0], [255, 100, 255])]),
    dict(segmentation_mode="color", color_patterns=[pattern("HSV", [-1, 0, 0], [255, 255, 255])]),
    dict(segmentation_mode="color", color_patterns=[pattern("RGB", [0, 0, 0], [256, 255, 255])]),
    dict(segmentation_mode="color", color_patterns=[pattern("HSV", [0, 0, 0], [255, 255, 255], hue_scale=180)]),
    dict(segmentation_mode="color", color_patterns=[pattern("RGB", [0, 0, 0], [255, 255, 255], False)]),
    [],
])
def test_invalid_recipe(bad):
    with pytest.raises(ValueError):
        validate_seg_params(bad)


def test_json_nested_roundtrip_and_no_default_mutation(tmp_path):
    p = color_params(pattern("HSV", [120, 40, 50], [170, 255, 255]))
    p["custom_note"] = "keep unknown metadata"
    path = tmp_path / "color.json"
    path.write_text(json.dumps(p), encoding="utf-8-sig")
    loaded = load_params_json(path)
    assert loaded == p
    loaded["color_patterns"][0]["lower"][0] = 0
    assert DEFAULT_PARAMS["color_patterns"] == []


def test_legacy_numeric_strings_and_missing_default(tmp_path):
    path = tmp_path / "old.json"
    path.write_text('{"blur_r": "1", "h_max": "135"}')
    assert load_params_json(path)["blur_r"] == 1
    assert load_params_json(tmp_path / "absent.json")["segmentation_mode"] == "legacy"


def test_explicit_missing_recipe_is_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_rule_seg_params(dict(seg_params_json=str(tmp_path / "missing.json")))


def test_legacy_mask_matches_original():
    spec = importlib.util.spec_from_file_location("legacy_ref", ROOT / "verification/legacy_segmentation_reference.py")
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    image = cv2.imread(str(IMAGE))
    assert np.array_equal(segment_objects(image), original.segment_black_wires_white_bg(image))
    assert np.array_equal(segment_objects(image), segment_black_wires_white_bg(image))


def test_color_debug_and_empty_roi():
    p = color_params(pattern("RGB", [0, 0, 0], [255, 255, 255]))
    mask, debug = segment_objects(np.ones((10, 10, 3), np.uint8), p, True)
    assert np.array_equal(mask, debug["wire_mask"])
    assert len(debug["pattern_masks"]) == 1
    with pytest.raises(ValueError):
        segment_objects(np.zeros((0, 0, 3), np.uint8), p)


def test_small_components_and_holes():
    image = np.zeros((80, 160, 3), np.uint8)
    image[20:50, 10:140] = [255, 0, 0]
    image[30:35, 40:45] = 0
    image[2:4, 2:4] = [255, 0, 0]
    p = color_params(pattern("RGB", [0, 0, 240], [10, 10, 255]))
    p.update(use_fill_holes=1, min_area=20, min_len=50, min_ratio_x10=20)
    mask = segment_objects(image, p)
    assert mask[32, 42] == 255
    assert mask[2, 2] == 0
    assert mask[25, 60] == 255


def test_thickness_known_strip():
    image = np.zeros((100, 250, 3), np.uint8)
    image[40:60, 20:230] = [255, 0, 0]
    mask = segment_objects(image, color_params(pattern("RGB", [0, 0, 240], [10, 10, 255])))
    result, _, _ = measure_thickness(mask, px_per_mm=10)
    assert result["median_thickness_px"] == pytest.approx(20)
    assert result["median_thickness_mm"] == pytest.approx(2)


def test_csv_relative_recipe_resolution(tmp_path, monkeypatch):
    product = tmp_path / "project/config/products"
    product.mkdir(parents=True)
    params = tmp_path / "project/config/blue.json"
    params.write_text(json.dumps(color_params(pattern("RGB", [0, 0, 0], [255, 255, 255]))))
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    csv_path = product / "product.csv"
    row = dict(roi_id="blue", camera="CAM1", model_name="", class_id="0", class_name="wire",
               detect_x_min=0, detect_y_min=0, detect_x_max=615, detect_y_max=424,
               compare_x_min=0, compare_y_min=0, compare_x_max=615, compare_y_max=424,
               confidence=0.5, check_mode="measure_thickness", seg_params_json="config/blue.json")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        writer.writeheader()
        writer.writerow(row)
    rules = load_product_csv(str(csv_path))
    assert len(rules) == 1
    assert resolve_params_path(rules[0]["seg_params_json"], rules[0]["_csv_path"]) == str(params)
    assert load_rule_seg_params(rules[0])["segmentation_mode"] == "color"


@pytest.mark.parametrize("fixed_roi", [False, True])
def test_image1_main_batch_tuner_mask_consistent(fixed_roi, tmp_path):
    env = real_flows()
    path = sampled_recipe(tmp_path)
    updates = dict(fix_x1=300, fix_y1=120, fix_x2=400, fix_y2=220) if fixed_roi else {}
    rule = rule_for(path, **updates)
    image = cv2.imread(str(IMAGE))
    preview_mask = segment_objects(image, load_params_json(path))
    online, online_gui = env["run_detection_for_cam"]("CAM1", image, [rule], 1)
    batch, batch_gui = env["run_single_image"](str(IMAGE), "image1.png", "CAM1", [rule])
    assert online[0]["pass"], online[0]
    assert batch[0]["pass"] == "OK", batch[0]
    assert online_gui[0]["thickness_result"] == batch_gui[0]["thickness_result"]
    assert np.array_equal(online_gui[0]["thickness_vis"]["dist"], batch_gui[0]["thickness_vis"]["dist"])
    if fixed_roi:
        expected, expected_dist, _, _ = measure_thickness_in_roi(preview_mask, (300, 120, 400, 220), px_per_mm=10)
    else:
        expected, expected_dist, _ = measure_thickness(preview_mask, px_per_mm=10)
    assert online_gui[0]["thickness_result"] == expected
    assert np.array_equal(online_gui[0]["thickness_vis"]["dist"], expected_dist)
    assert preview_mask[160, 350] == 255
    assert preview_mask[80, 80] == 0
    assert preview_mask[185, 250] == 0


def test_main_batch_missing_recipe_returns_ng(tmp_path):
    env = real_flows()
    rule = rule_for(tmp_path / "missing.json")
    online, _ = env["run_detection_for_cam"]("CAM1", cv2.imread(str(IMAGE)), [rule], 1)
    batch, _ = env["run_single_image"](str(IMAGE), "image1.png", "CAM1", [rule])
    assert online[0]["pass"] is False
    assert batch[0]["pass"] == "NG"
    assert "JSON not found" in online[0]["reason"]
    assert "JSON not found" in batch[0]["reason"]


def test_main_batch_no_scale_still_ng(tmp_path):
    env = real_flows()
    rule = rule_for(sampled_recipe(tmp_path), px_per_mm=None)
    online, _ = env["run_detection_for_cam"]("CAM1", cv2.imread(str(IMAGE)), [rule], 1)
    batch, _ = env["run_single_image"](str(IMAGE), "image1.png", "CAM1", [rule])
    assert online[0]["pass"] is False
    assert batch[0]["pass"] == "NG"
    assert "MEASUREMENT_FAILED" in online[0]["reason"]


def test_tuner_collect_preserves_patterns_and_unknown_keys_without_qt():
    tree = ast.parse((ROOT / "seg_tuner_dialog.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SegTunerDialog")
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_collect_params")
    env = dict(deepcopy=deepcopy)
    exec(compile(ast.Module(body=[method], type_ignores=[]), "tuner_collect", "exec"), env)
    pat = pattern("RGB", [0, 0, 240], [10, 10, 255])
    fake = SimpleNamespace(current_params={"custom_note": "keep", "blur_r": 2},
                           _spinbox_widgets={"blur_r": SimpleNamespace(value=lambda: 1)},
                           _checkbox_widgets={"use_fill_holes": SimpleNamespace(isChecked=lambda: False)},
                           mode=SimpleNamespace(currentData=lambda: "color"),
                           pattern_widgets=[SimpleNamespace(collect=lambda: pat)])
    assert env["_collect_params"](fake) == {
        "custom_note": "keep", "blur_r": 1, "use_fill_holes": 0,
        "segmentation_mode": "color", "color_patterns": [pat]}


def test_all_python_syntax():
    for path in ROOT.rglob("*.py"):
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))


def test_disabled_invalid_pattern_does_not_block_valid_pattern():
    p = color_params(pattern("RGB", [0, 0, 240], [10, 10, 255]),
                     pattern("RGB", [200, 0, 0], [100, 255, 255], False))
    assert segment_objects(np.uint8([[[255, 0, 0]]]), p).tolist() == [[255]]


def test_invalid_enabled_string():
    p = color_params(pattern("RGB", [0, 0, 0], [255, 255, 255], "false"))
    with pytest.raises(ValueError):
        validate_seg_params(p)
