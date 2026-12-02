import json
import re
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal, QRectF
from PySide6.QtGui import QImage, QPixmap, QPainter, QPen, QColor
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout,
    QLabel, QMessageBox, QPushButton, QScrollArea, QSlider, QSpinBox,
    QSplitter, QTabWidget, QVBoxLayout, QWidget,
)
from modules.segmentation import (
    DEFAULT_PARAMS, draw_yellow_contours, segment_objects, validate_seg_params,
)

from modules.color_sampling import display_rect_to_image, estimate_color_range

PARAM_DEFS = {
    "blur_r": (0, 20, 1, 2),
    "h_min": (0, 180, 1, 0), "h_max": (0, 180, 1, 135),
    "green_s_min": (0, 255, 1, 170), "green_v_min": (0, 255, 1, 73),
    "white_s_max": (0, 255, 1, 99), "white_v_min": (0, 255, 1, 125),
    "white_near_r": (0, 100, 1, 14), "dark_v_max": (0, 255, 1, 95),
    "glare_s_max": (0, 255, 1, 95), "glare_v_min": (0, 255, 1, 65),
    "glare_v_max": (0, 255, 1, 170), "near_r": (0, 100, 1, 5),
    "open_r": (0, 20, 1, 1), "open_iter": (0, 10, 1, 1),
    "close_r": (0, 20, 1, 4), "close_iter": (0, 10, 1, 2),
    "min_area": (0, 100000, 10, 250), "min_len": (0, 5000, 1, 45),
    "min_ratio_x10": (0, 100, 1, 18), "line_thick": (1, 10, 1, 2),
}
BOOL_PARAMS = {"use_fill_holes": 1}
LEGACY_KEYS = {
    "h_min", "h_max", "green_s_min", "green_v_min", "white_s_max",
    "white_v_min", "white_near_r", "dark_v_max", "glare_s_max",
    "glare_v_min", "glare_v_max", "near_r",
}


class SampleImageLabel(QLabel):
    """Drag a sample rectangle; keep its coordinates in the original ROI."""
    region_selected = Signal(int, int, int, int)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.selection_enabled = False
        self.image_size = (0, 0)
        self.sample_bounds = None
        self._drag_start = None
        self._drag_end = None

    def _pixmap_rect(self):
        pix = self.pixmap()
        if pix is None or pix.isNull():
            return None
        ratio = pix.devicePixelRatioF()
        width, height = pix.width() / ratio, pix.height() / ratio
        area = self.contentsRect()
        return QRectF(area.x() + (area.width() - width) / 2,
                      area.y() + (area.height() - height) / 2, width, height)

    def set_selection_enabled(self, enabled):
        self.selection_enabled = bool(enabled)
        self.setCursor(Qt.CrossCursor if enabled else Qt.ArrowCursor)
        if not enabled:
            self._drag_start = self._drag_end = None
        self.update()

    def clear_sample(self):
        self.sample_bounds = None
        self._drag_start = self._drag_end = None
        self.update()

    def mousePressEvent(self, event):
        rect = self._pixmap_rect()
        if (self.selection_enabled and event.button() == Qt.LeftButton and
                rect is not None and rect.contains(event.position())):
            self._drag_start = (event.position().x() - rect.x(), event.position().y() - rect.y())
            self._drag_end = self._drag_start
            event.accept()
            self.update()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._drag_start is not None:
            rect = self._pixmap_rect()
            if rect is not None:
                self._drag_end = (
                    max(0.0, min(rect.width(), event.position().x() - rect.x())),
                    max(0.0, min(rect.height(), event.position().y() - rect.y())))
                self.update()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.LeftButton and self._drag_start is not None:
            self.mouseMoveEvent(event)
            rect = self._pixmap_rect()
            start, end = self._drag_start, self._drag_end
            self._drag_start = self._drag_end = None
            if (rect is not None and abs(start[0] - end[0]) >= 2 and
                    abs(start[1] - end[1]) >= 2):
                self.sample_bounds = display_rect_to_image(
                    start, end, self.image_size, (rect.width(), rect.height()))
                self.region_selected.emit(*self.sample_bounds)
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event):
        super().paintEvent(event)
        rect = self._pixmap_rect()
        if rect is None:
            return
        if self._drag_start is not None and self._drag_end is not None:
            ax, ay = self._drag_start
            bx, by = self._drag_end
            selection = QRectF(rect.x() + min(ax, bx), rect.y() + min(ay, by),
                               abs(bx - ax), abs(by - ay))
        elif self.sample_bounds is not None and min(self.image_size) > 0:
            x1, y1, x2, y2 = self.sample_bounds
            w, h = self.image_size
            selection = QRectF(rect.x() + x1 * rect.width() / w,
                               rect.y() + y1 * rect.height() / h,
                               (x2 - x1) * rect.width() / w,
                               (y2 - y1) * rect.height() / h)
        else:
            return
        painter = QPainter(self)
        painter.setClipRect(rect)
        painter.setPen(QPen(QColor(255, 170, 0), 2, Qt.DashLine))
        painter.setBrush(QColor(255, 170, 0, 35))
        painter.drawRect(selection)
        painter.end()


class ColorPatternWidget(QWidget):
    """Three paired threshold sliders and histograms, like Inspection_QCS."""
    def __init__(self, pattern, on_change):
        super().__init__()
        self.on_change = on_change
        self.original_pattern = deepcopy(pattern)
        self._loading = True
        layout = QVBoxLayout(self)
        top = QHBoxLayout()
        self.enabled = QCheckBox("Dùng pattern này")
        self.enabled.setChecked(bool(pattern.get("enabled", True)))
        self.mode = QComboBox()
        self.mode.addItems(["HSV", "RGB"])
        self.mode.setCurrentText(str(pattern.get("mode", "HSV")).upper())
        self.hue_scale = pattern.get("hue_scale", 255)
        top.addWidget(self.enabled)
        top.addWidget(QLabel("Color Mode"))
        top.addWidget(self.mode)
        top.addStretch()
        layout.addLayout(top)
        self.labels, self.histograms = [], []
        self.lower, self.upper = [], []
        self.lower_sliders, self.upper_sliders = [], []
        for ch in range(3):
            label = QLabel()
            hist = QLabel()
            hist.setFixedSize(256, 48)
            layout.addWidget(label)
            row = QHBoxLayout()
            row.addWidget(hist)
            thresholds = QVBoxLayout()
            controls = []
            for name, values in (("Lower", pattern.get("lower", [0, 0, 0])),
                                 ("Upper", pattern.get("upper", [255, 255, 255]))):
                ctl = QHBoxLayout()
                ctl.addWidget(QLabel(name))
                slider = QSlider(Qt.Horizontal)
                slider.setRange(0, 255)
                spin = QSpinBox()
                spin.setRange(0, 255)
                spin.setValue(int(values[ch]))
                slider.setValue(spin.value())
                slider.valueChanged.connect(spin.setValue)
                spin.valueChanged.connect(slider.setValue)
                spin.valueChanged.connect(self._changed)
                ctl.addWidget(slider, 1)
                ctl.addWidget(spin)
                thresholds.addLayout(ctl)
                controls.append((slider, spin))
            row.addLayout(thresholds, 1)
            layout.addLayout(row)
            self.labels.append(label)
            self.histograms.append(hist)
            self.lower_sliders.append(controls[0][0])
            self.lower.append(controls[0][1])
            self.upper_sliders.append(controls[1][0])
            self.upper.append(controls[1][1])
        self.enabled.toggled.connect(self._changed)
        self.mode.currentTextChanged.connect(self._mode_changed)
        self._update_channel_labels()
        self._loading = False

    def _update_channel_labels(self):
        hsv = self.mode.currentText() == "HSV"
        names = [f"Hue (H, 0–{self.hue_scale})", "Saturation (S)", "Value (V)"] if hsv else ["Red (R)", "Green (G)", "Blue (B)"]
        for ch, label in enumerate(self.labels):
            label.setText(names[ch])
            limit = self.hue_scale if hsv and ch == 0 else 255
            for ctl in (self.lower[ch], self.upper[ch], self.lower_sliders[ch], self.upper_sliders[ch]):
                ctl.setMaximum(limit)

    def _mode_changed(self, *_):
        # Switching color spaces does not reinterpret existing numeric ranges.
        self._loading = True
        self.hue_scale = 255
        self._update_channel_labels()
        for lo, hi in zip(self.lower, self.upper):
            lo.setValue(0)
            hi.setValue(255)
        self._loading = False
        self._changed()

    def _changed(self, *_):
        if not self._loading:
            self.on_change()

    def collect(self):
        return {**self.original_pattern,
            "enabled": self.enabled.isChecked(), "mode": self.mode.currentText(),
            "hue_scale": self.hue_scale,
            "lower": [ctl.value() for ctl in self.lower],
            "upper": [ctl.value() for ctl in self.upper],
        }

    def set_sample_region(self, sample_bgr, tolerance, trim_percent=2):
        lower, upper = estimate_color_range(
            sample_bgr, self.mode.currentText(), self.hue_scale,
            tolerance, trim_percent)
        self._loading = True
        try:
            for ch in range(3):
                self.lower[ch].setValue(lower[ch])
                self.upper[ch].setValue(upper[ch])
            self.enabled.setChecked(True)
        finally:
            self._loading = False
        self._changed()
        return lower, upper

    def refresh_histograms(self, crop):
        if self.mode.currentText() == "HSV":
            pixels = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            pixels[:, :, 0] = (pixels[:, :, 0].astype(np.float32) * self.hue_scale / 179).astype(np.uint8)
        else:
            pixels = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        for ch, label in enumerate(self.histograms):
            hist = np.bincount(pixels[:, :, ch].ravel(), minlength=256)
            image = np.full((48, 256, 3), 24, np.uint8)
            heights = (hist / max(1, hist.max()) * 42).astype(int)
            for x, height in enumerate(heights):
                if height:
                    image[44 - height:44, x] = [210, 210, 210]
            lo, hi = self.lower[ch].value(), self.upper[ch].value()
            if lo <= hi:
                image[45:, lo:hi + 1] = [255, 50, 50]
            else:
                image[45:, :hi + 1] = [255, 50, 50]
                image[45:, lo:] = [255, 50, 50]
            image[:, lo] = [255, 50, 50]
            image[:, hi] = [255, 50, 50]
            label.setPixmap(QPixmap.fromImage(QImage(image.data, 256, 48, 768, QImage.Format_RGB888).copy()))


class SegTunerDialog(QDialog):
    def __init__(self, parent, image_path, detect_roi, roi_id, initial_params=None,
                 params_path=None, save_dir=None):
        super().__init__(parent)
        self.setWindowTitle(f"SegParams HSV / RGB Tuner — {roi_id}")
        self.setMinimumSize(1100, 800)
        self.setModal(True)
        self.roi_id = roi_id
        self.saved_path = None
        self.params_path = params_path
        self.save_dir = Path(save_dir or "config")
        self._loading = True
        self._sample_regions = {}
        self._debounce_timer = QTimer(self)
        self._debounce_timer.setSingleShot(True)
        self._debounce_timer.timeout.connect(self._refresh_preview)
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Cannot load image: {image_path}")
        x1, y1, x2, y2 = map(int, detect_roi)
        h, w = image.shape[:2]
        if x1 < 0 or y1 < 0 or x2 > w or y2 > h or x2 <= x1 or y2 <= y1:
            raise ValueError("Detect ROI không hợp lệ hoặc nằm ngoài ảnh.")
        self.original_crop = image[y1:y2, x1:x2].copy()
        self.current_params = deepcopy(DEFAULT_PARAMS)
        if initial_params is not None:
            self.current_params.update(initial_params)
        validate_seg_params(self.current_params)
        self._build_ui()
        self._loading = False
        self._mode_changed()
        self._refresh_preview()

    def _build_ui(self):
        main = QVBoxLayout(self)
        self.mode = QComboBox()
        self.mode.addItem("Legacy — dây tối gần nền trắng", "legacy")
        self.mode.addItem("Color — chọn vật thể theo HSV / RGB", "color")
        self.mode.setCurrentIndex(0 if self.current_params["segmentation_mode"] == "legacy" else 1)
        main.addWidget(self.mode)
        self.mode.currentIndexChanged.connect(self._mode_changed)
        info = QLabel("Color: ghép OR các pattern. Hue 0–255 như Inspection_QCS; Lower H > Upper H lấy màu qua mốc 0.\n"
                      "Kéo chuột khoanh vùng màu mẫu trên ảnh Original để căn ngưỡng cho pattern đang chọn.\n"
                      "Chọn vùng nằm trong vật thể, tránh nền/chữ đánh dấu; sau đó chỉnh Lower/Upper nếu cần.")
        info.setWordWrap(True)
        main.addWidget(info)
        splitter = QSplitter(Qt.Vertical)
        main.addWidget(splitter, 1)
        images = QWidget()
        image_layout = QHBoxLayout(images)
        self.label_original = SampleImageLabel("Original")
        self.label_mask = QLabel("Mask")
        self.label_overlay = QLabel("Overlay")
        for label in (self.label_original, self.label_mask, self.label_overlay):
            label.setAlignment(Qt.AlignCenter)
            label.setMinimumSize(300, 200)
            label.setStyleSheet("border:1px solid #555; background:#222;")
            image_layout.addWidget(label, 1)
        self.label_original.image_size = (self.original_crop.shape[1], self.original_crop.shape[0])
        self.label_original.region_selected.connect(self._sample_region)
        splitter.addWidget(images)
        self.controls = QTabWidget()
        splitter.addWidget(self.controls)
        color_panel = QWidget()
        color_layout = QVBoxLayout(color_panel)
        sample_row = QHBoxLayout()
        self.btn_select_sample = QPushButton("Khoanh vùng màu mẫu")
        self.btn_select_sample.setCheckable(True)
        self.btn_select_sample.setChecked(True)
        self.btn_select_sample.toggled.connect(self._update_sample_selection)
        sample_row.addWidget(self.btn_select_sample)
        sample_row.addWidget(QLabel("Dung sai ±"))
        self.tolerance = QSpinBox()
        self.tolerance.setRange(0, 127)
        self.tolerance.setValue(25)
        self.tolerance.valueChanged.connect(self._reapply_sample)
        sample_row.addWidget(self.tolerance)
        sample_row.addWidget(QLabel("Loại điểm nhiễu mỗi đầu (%)"))
        self.trim_percent = QSpinBox()
        self.trim_percent.setRange(0, 20)
        self.trim_percent.setValue(2)
        self.trim_percent.valueChanged.connect(self._reapply_sample)
        sample_row.addWidget(self.trim_percent)
        clear_sample = QPushButton("Xóa vùng mẫu")
        clear_sample.clicked.connect(self._clear_sample)
        sample_row.addWidget(clear_sample)
        sample_row.addStretch()
        color_layout.addLayout(sample_row)
        self.sample_status = QLabel("Chọn pattern rồi kéo chuột trên Original để khoanh vùng màu mẫu.")
        self.sample_status.setWordWrap(True)
        color_layout.addWidget(self.sample_status)
        self.pattern_tabs = QTabWidget()
        self.pattern_widgets = []
        patterns = self.current_params.get("color_patterns", [])
        # Keep extra saved patterns rather than silently dropping them.
        for idx in range(max(3, len(patterns))):
            pat = patterns[idx] if idx < len(patterns) else {
                "enabled": idx == 0, "mode": "HSV", "lower": [0, 0, 0], "upper": [255, 255, 255],
            }
            widget = ColorPatternWidget(pat, self._debounce_refresh)
            self.pattern_widgets.append(widget)
            self.pattern_tabs.addTab(widget, f"Pattern {idx + 1}")
            widget.mode.currentTextChanged.connect(
                lambda _mode, index=idx: self._reapply_sample(index=index))
        self.pattern_tabs.currentChanged.connect(self._show_current_sample)
        color_layout.addWidget(self.pattern_tabs)
        self.controls.addTab(color_panel, "HSV / RGB")
        self._slider_widgets, self._spinbox_widgets, self._checkbox_widgets = {}, {}, {}
        for title, legacy in (("Lọc mask / hình dạng", False), ("Legacy", True)):
            panel = QWidget()
            form = QFormLayout(panel)
            form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
            for name in PARAM_DEFS:
                if (name in LEGACY_KEYS) == legacy:
                    self._add_slider_row(form, name)
            if not legacy:
                checkbox = QCheckBox()
                checkbox.setChecked(bool(self.current_params["use_fill_holes"]))
                checkbox.toggled.connect(self._debounce_refresh)
                self._checkbox_widgets["use_fill_holes"] = checkbox
                form.addRow("use_fill_holes", checkbox)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setWidget(panel)
            self.controls.addTab(scroll, title)
        self.status = QLabel()
        self.status.setWordWrap(True)
        main.addWidget(self.status)
        buttons = QHBoxLayout()
        self.btn_save = QPushButton("Save && Apply")
        self.btn_save.clicked.connect(self._on_save)
        cancel = QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addStretch()
        buttons.addWidget(self.btn_save)
        buttons.addWidget(cancel)
        main.addLayout(buttons)

    def _add_slider_row(self, form, name):
        pmin, pmax, pstep, default = PARAM_DEFS[name]
        current = int(self.current_params.get(name, default))
        pmax = max(pmax, current)
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        slider = QSlider(Qt.Horizontal)
        spin = QSpinBox()
        for ctl in (slider, spin):
            ctl.setRange(pmin, pmax)
            ctl.setSingleStep(pstep)
            ctl.setValue(current)
        slider.valueChanged.connect(spin.setValue)
        spin.valueChanged.connect(slider.setValue)
        spin.valueChanged.connect(self._debounce_refresh)
        layout.addWidget(slider, 1)
        layout.addWidget(spin)
        self._slider_widgets[name], self._spinbox_widgets[name] = slider, spin
        form.addRow(name, row)

    def _mode_changed(self, *_):
        color = self.mode.currentData() == "color"
        self.controls.setTabEnabled(0, color)
        self.controls.setTabEnabled(2, not color)
        self.controls.setCurrentIndex(0 if color else 2)
        self._update_sample_selection()
        self._debounce_refresh()

    def _debounce_refresh(self, *_):
        if not self._loading:
            self._debounce_timer.start(150)

    def _collect_params(self):
        params = deepcopy(self.current_params)
        params.update({name: ctl.value() for name, ctl in self._spinbox_widgets.items()})
        params.update({name: int(ctl.isChecked()) for name, ctl in self._checkbox_widgets.items()})
        params["segmentation_mode"] = self.mode.currentData()
        params["color_patterns"] = [widget.collect() for widget in self.pattern_widgets]
        return params

    def _set_image(self, label, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_GRAY2RGB if bgr.ndim == 2 else cv2.COLOR_BGR2RGB)
        rgb = np.ascontiguousarray(rgb)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
        label.setPixmap(QPixmap.fromImage(image).scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _refresh_preview(self):
        params = self._collect_params()
        crop = self.original_crop
        self._set_image(self.label_original, crop)
        for widget in self.pattern_widgets:
            widget.refresh_histograms(crop)
        try:
            mask = segment_objects(crop, params)
            self._set_image(self.label_mask, mask)
            self._set_image(self.label_overlay, draw_yellow_contours(crop, mask, params["line_thick"]))
            count = int(np.count_nonzero(mask))
            self.status.setText(f"Mask: {count} / {mask.size} pixels ({100 * count / mask.size:.1f}%). "
                                "Preview dùng cùng hàm segment_objects với main và batch.")
            self.btn_save.setEnabled(True)
        except Exception as exc:
            self.label_mask.clear()
            self.label_overlay.clear()
            self.status.setText(f"Lỗi cấu hình: {exc}")
            self.btn_save.setEnabled(False)

    def _update_sample_selection(self, *_):
        if hasattr(self, "btn_select_sample"):
            self.label_original.set_selection_enabled(
                self.mode.currentData() == "color" and self.btn_select_sample.isChecked())

    def _sample_region(self, x1, y1, x2, y2):
        if self.mode.currentData() != "color":
            return
        index = self.pattern_tabs.currentIndex()
        self._sample_regions[index] = (x1, y1, x2, y2)
        self._reapply_sample(index=index)

    def _reapply_sample(self, *_, index=None):
        if self._loading or self.mode.currentData() != "color":
            return
        if index is None:
            index = self.pattern_tabs.currentIndex()
        bounds = self._sample_regions.get(index)
        if bounds is None:
            return
        x1, y1, x2, y2 = bounds
        # Match the full-ROI blur performed by segment_objects before sampling.
        image = self.original_crop
        radius = self._spinbox_widgets["blur_r"].value()
        if radius > 0:
            size = 2 * radius + 1
            image = cv2.GaussianBlur(image, (size, size), 0)
        sample = image[y1:y2, x1:x2]
        try:
            widget = self.pattern_widgets[index]
            lower, upper = widget.set_sample_region(
                sample, self.tolerance.value(), self.trim_percent.value())
            message = (f"Pattern {index + 1}: vùng mẫu ({x1}, {y1})–({x2}, {y2}), "
                       f"{sample.shape[0] * sample.shape[1]} pixels; "
                       f"{widget.mode.currentText()} Lower={lower}, Upper={upper}.")
            if index == self.pattern_tabs.currentIndex():
                self.sample_status.setText(message)
        except Exception as exc:
            self.sample_status.setText(f"Không lấy được mẫu: {exc}")
        self._debounce_refresh()

    def _show_current_sample(self, *_):
        index = self.pattern_tabs.currentIndex()
        self.label_original.sample_bounds = self._sample_regions.get(index)
        self.label_original.update()
        if index in self._sample_regions:
            bounds = self._sample_regions[index]
            self.sample_status.setText(
                f"Pattern {index + 1}: vùng mẫu {bounds}. "
                "Đổi dung sai để tính lại; Lower/Upper vẫn có thể chỉnh tay.")
        else:
            self.sample_status.setText(
                f"Pattern {index + 1}: chưa có vùng mẫu. Kéo chuột trên Original để chọn.")

    def _clear_sample(self, *_):
        self._sample_regions.pop(self.pattern_tabs.currentIndex(), None)
        self.label_original.clear_sample()
        self.sample_status.setText("Đã xóa vùng mẫu; giữ nguyên ngưỡng hiện tại.")

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if hasattr(self, "btn_save"):
            self._debounce_refresh()

    def _on_save(self):
        params = self._collect_params()
        try:
            validate_seg_params(params)
            safe_id = re.sub(r"[^\w.-]", "_", str(self.roi_id))
            suggested = self.params_path or str(self.save_dir / f"seg_params_{safe_id}.json")
            filename, _ = QFileDialog.getSaveFileName(self, "Lưu Segmentation JSON", suggested, "JSON (*.json)")
            if not filename:
                return
            path = Path(filename)
            if path.suffix.lower() != ".json":
                path = path.with_suffix(".json")
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(params, f, ensure_ascii=False, indent=4)
            self.saved_path = str(path.resolve())
            self.accept()
        except Exception as exc:
            QMessageBox.critical(self, "Không lưu được SegParams", str(exc))

    def get_saved_path(self):
        return self.saved_path
