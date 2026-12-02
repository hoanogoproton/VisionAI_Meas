"""Rectangular color sampling regressions; Qt-independent math and AST hooks."""
import ast
from pathlib import Path
from types import SimpleNamespace
import sys
import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from modules.color_sampling import display_rect_to_image, estimate_color_range


@pytest.mark.parametrize("start,end,expected", [
    ((10, 20), (50, 60), (20, 40, 100, 120)),
    ((50, 60), (10, 20), (20, 40, 100, 120)),
    ((10, 20), (200, 200), (20, 40, 200, 160)),
    ((-10, -20), (50, 60), (0, 0, 100, 120)),
])
def test_drag_coordinates_scale_clamp_reverse(start, end, expected):
    assert display_rect_to_image(start, end, (200, 160), (100, 80)) == expected


@pytest.mark.parametrize("start,end,size,display", [
    ((1, 1), (1, 2), (10, 10), (10, 10)),
    ((1, 1), (2, 1), (10, 10), (10, 10)),
    ((1, 1), (2, 2), (0, 10), (10, 10)),
])
def test_empty_drag_rejected(start, end, size, display):
    with pytest.raises(ValueError):
        display_rect_to_image(start, end, size, display)


def test_fractional_coordinates_cover_pixels():
    assert display_rect_to_image((1.1, 2.2), (3.3, 4.4), (100, 100), (50, 50)) == (2, 4, 7, 9)


def test_rgb_range_from_whole_region():
    sample = np.uint8([[[10, 20, 30], [40, 50, 60]]])
    assert estimate_color_range(sample, "RGB", tolerance=5, trim_percent=0) == ([25, 15, 5], [65, 55, 45])


def test_rgb_outlier_rejection_and_clamp():
    sample = np.full((10, 10, 3), [50, 100, 150], np.uint8)
    sample[0, 0] = 255
    sample[0, 1] = 0
    assert estimate_color_range(sample, "RGB", tolerance=10, trim_percent=2) == ([140, 90, 40], [160, 110, 60])


@pytest.mark.parametrize("scale", [179, 255])
def test_hsv_region_red_wrap(scale):
    hsv = np.uint8([[[178, 240, 240], [1, 240, 240]]])
    lower, upper = estimate_color_range(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), "HSV", scale, 5, 0)
    assert lower[0] > upper[0]
    assert lower[1] <= upper[1] and lower[2] <= upper[2]


@pytest.mark.parametrize("level", [0, 80, 255])
def test_neutral_sample_does_not_restrict_hue(level):
    lower, upper = estimate_color_range(np.full((8, 8, 3), level, np.uint8))
    assert (lower[0], upper[0]) == (0, 255)


def test_large_hue_tolerance_full_domain():
    hsv = np.uint8([[[10, 255, 255], [160, 255, 255]]])
    lower, upper = estimate_color_range(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), tolerance=127, trim_percent=0)
    assert (lower[0], upper[0]) == (0, 255)


@pytest.mark.parametrize("sample,kwargs", [
    (np.zeros((0, 0, 3), np.uint8), {}),
    (np.zeros((2, 2), np.uint8), {}),
    (np.zeros((2, 2, 3), np.float32), {}),
    (np.zeros((2, 2, 3), np.uint8), {"mode": "LAB"}),
    (np.zeros((2, 2, 3), np.uint8), {"hue_scale": 180}),
    (np.zeros((2, 2, 3), np.uint8), {"tolerance": -1}),
    (np.zeros((2, 2, 3), np.uint8), {"trim_percent": 50}),
])
def test_invalid_sample_inputs(sample, kwargs):
    with pytest.raises(ValueError):
        estimate_color_range(sample, **kwargs)


def methods(class_name, names, env):
    tree = ast.parse((ROOT / "seg_tuner_dialog.py").read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    nodes = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "tuner_sampling", "exec"), env)
    return env


class Control:
    def __init__(self, value):
        self.current = value
    def value(self):
        return self.current
    def setValue(self, value):
        self.current = value
    def setChecked(self, value):
        self.current = value


def test_pattern_sets_all_sliders_and_enables_only_itself():
    env = methods("ColorPatternWidget", {"set_sample_region"}, {"estimate_color_range": estimate_color_range})
    changes = []
    fake = SimpleNamespace(mode=SimpleNamespace(currentText=lambda: "RGB"), hue_scale=255,
                           lower=[Control(0) for _ in range(3)], upper=[Control(255) for _ in range(3)],
                           enabled=Control(False), _loading=False, _changed=lambda: changes.append(True))
    result = env["set_sample_region"](fake, np.full((5, 5, 3), [10, 20, 30], np.uint8), 5, 0)
    assert result == ([25, 15, 5], [35, 25, 15])
    assert [x.value() for x in fake.lower] == result[0]
    assert fake.enabled.current and fake._loading is False
    assert len(changes) == 1


def test_reapply_uses_full_roi_blur_and_current_pattern():
    env = methods("SegTunerDialog", {"_reapply_sample"}, {"cv2": cv2})
    samples, statuses, refreshes = [], [], []
    image = np.zeros((20, 20, 3), np.uint8)
    image[5:15, 5:15] = [50, 100, 150]
    fake = SimpleNamespace(
        _loading=False, mode=SimpleNamespace(currentData=lambda: "color"),
        pattern_tabs=SimpleNamespace(currentIndex=lambda: 1),
        _sample_regions={1: (5, 5, 15, 15)}, original_crop=image,
        _spinbox_widgets={"blur_r": Control(1)}, tolerance=Control(15), trim_percent=Control(2),
        pattern_widgets=[None, SimpleNamespace(
            mode=SimpleNamespace(currentText=lambda: "RGB"),
            set_sample_region=lambda sample, tol, trim: (samples.append((sample.copy(), tol, trim)) or ([0, 0, 0], [255, 255, 255])))],
        sample_status=SimpleNamespace(setText=statuses.append),
        _debounce_refresh=lambda: refreshes.append(True))
    env["_reapply_sample"](fake)
    assert np.array_equal(samples[0][0], cv2.GaussianBlur(image, (3, 3), 0)[5:15, 5:15])
    assert samples[0][1:] == (15, 2)
    assert "Pattern 2" in statuses[0] and "100 pixels" in statuses[0]
    assert len(refreshes) == 1


def test_region_saved_per_pattern_and_legacy_ignored():
    env = methods("SegTunerDialog", {"_sample_region"}, {})
    calls = []
    fake = SimpleNamespace(mode=SimpleNamespace(currentData=lambda: "color"),
                           pattern_tabs=SimpleNamespace(currentIndex=lambda: 2),
                           _sample_regions={0: (0, 0, 3, 3)},
                           _reapply_sample=lambda **kwargs: calls.append(kwargs))
    env["_sample_region"](fake, 5, 6, 15, 16)
    assert fake._sample_regions == {0: (0, 0, 3, 3), 2: (5, 6, 15, 16)}
    assert calls == [{"index": 2}]
    fake.mode.currentData = lambda: "legacy"
    env["_sample_region"](fake, 1, 1, 2, 2)
    assert len(calls) == 1


def test_clear_region_does_not_change_thresholds():
    env = methods("SegTunerDialog", {"_clear_sample"}, {})
    clear, messages = [], []
    fake = SimpleNamespace(pattern_tabs=SimpleNamespace(currentIndex=lambda: 1),
                           _sample_regions={0: (0, 0, 3, 3), 1: (5, 5, 8, 8)},
                           label_original=SimpleNamespace(clear_sample=lambda: clear.append(True)),
                           sample_status=SimpleNamespace(setText=messages.append))
    env["_clear_sample"](fake)
    assert fake._sample_regions == {0: (0, 0, 3, 3)}
    assert len(clear) == 1 and "giữ nguyên ngưỡng" in messages[0]


def test_no_fixed_color_preset_in_tuner():
    source = (ROOT / "seg_tuner_dialog.py").read_text(encoding="utf-8")
    assert "preset" not in source.lower()
    assert "_sample_pixel" not in source
    assert "region_selected.connect(self._sample_region)" in source
