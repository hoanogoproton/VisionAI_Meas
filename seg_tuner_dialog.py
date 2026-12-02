import json
from pathlib import Path

import cv2
import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from modules.segmentation import (
    DEFAULT_PARAMS,
    draw_yellow_contours,
    segment_black_wires_white_bg,
)

# ============================================================
# Param definitions: name -> (min, max, step, default)
# ============================================================

PARAM_DEFS = {
    "blur_r": (0, 20, 1, 2),
    "h_min": (0, 180, 1, 0),
    "h_max": (0, 180, 1, 135),
    "green_s_min": (0, 255, 1, 170),
    "green_v_min": (0, 255, 1, 73),
    "white_s_max": (0, 255, 1, 99),
    "white_v_min": (0, 255, 1, 125),
    "white_near_r": (0, 100, 1, 14),
    "dark_v_max": (0, 255, 1, 95),
    "glare_s_max": (0, 255, 1, 95),
    "glare_v_min": (0, 255, 1, 65),
    "glare_v_max": (0, 255, 1, 170),
    "near_r": (0, 100, 1, 5),
    "open_r": (0, 20, 1, 1),
    "open_iter": (0, 10, 1, 1),
    "close_r": (0, 20, 1, 4),
    "close_iter": (0, 10, 1, 2),
    "min_area": (0, 5000, 10, 250),
    "min_len": (0, 500, 1, 45),
    "min_ratio_x10": (1, 100, 1, 18),
    "line_thick": (1, 10, 1, 2),
}

# Params that use a checkbox instead of slider+spinbox
BOOL_PARAMS = {"use_fill_holes": 1}




class SegTunerDialog(QDialog):
    def __init__(
        self,
        parent,
        image_path: str,
        detect_roi: tuple[int, int, int, int],
        roi_id: str,
        initial_params: dict | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(f"SegParams Tuner  -  {roi_id}")
        self.setMinimumSize(1100, 800)
        self.setModal(True)

        self.roi_id = roi_id
        self.saved_path = None
        self._debounce_timer = None

        # Load and crop the image
        full_image = cv2.imread(image_path)
        if full_image is None:
            raise ValueError(f"Cannot load image: {image_path}")

        x1, y1, x2, y2 = detect_roi
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
        self.original_crop = full_image[y1:y2, x1:x2].copy()

        # Merge initial params on top of defaults
        self.current_params = DEFAULT_PARAMS.copy()
        if initial_params is not None:
            self.current_params.update(initial_params)

        self._build_ui()
        self._refresh_preview()

    # ========================================================
    # UI Building
    # ========================================================

    def _build_ui(self):
        main_layout = QVBoxLayout(self)

        splitter = QSplitter(Qt.Orientation.Vertical)
        main_layout.addWidget(splitter)

        # --- Image panel ---
        image_widget = QWidget()
        image_layout = QHBoxLayout(image_widget)

        self.label_original = QLabel("Original")
        self.label_original.setAlignment(Qt.AlignCenter)
        self.label_original.setMinimumSize(320, 240)
        self.label_original.setStyleSheet(
            "border: 1px solid #555; background-color: #222;"
        )

        self.label_mask = QLabel("Mask")
        self.label_mask.setAlignment(Qt.AlignCenter)
        self.label_mask.setMinimumSize(320, 240)
        self.label_mask.setStyleSheet(
            "border: 1px solid #555; background-color: #222;"
        )

        self.label_overlay = QLabel("Overlay")
        self.label_overlay.setAlignment(Qt.AlignCenter)
        self.label_overlay.setMinimumSize(320, 240)
        self.label_overlay.setStyleSheet(
            "border: 1px solid #555; background-color: #222;"
        )

        image_layout.addWidget(self.label_original, 1)
        image_layout.addWidget(self.label_mask, 1)
        image_layout.addWidget(self.label_overlay, 1)

        splitter.addWidget(image_widget)

        # --- Slider panel ---
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        slider_widget = QWidget()
        self.slider_layout = QFormLayout(slider_widget)
        self.slider_layout.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )

        self._slider_widgets = {}
        self._spinbox_widgets = {}
        self._checkbox_widgets = {}

        for param_name in DEFAULT_PARAMS:
            if param_name in BOOL_PARAMS:
                self._add_checkbox_row(param_name)
            else:
                self._add_slider_row(param_name)

        scroll.setWidget(slider_widget)
        splitter.addWidget(scroll)

        # --- Button row ---
        button_layout = QHBoxLayout()

        self.btn_save = QPushButton("Save && Apply")
        self.btn_save.clicked.connect(self._on_save)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self.reject)

        button_layout.addStretch()
        button_layout.addWidget(self.btn_save)
        button_layout.addWidget(self.btn_cancel)

        main_layout.addLayout(button_layout)

    def _add_slider_row(self, name):
        pmin, pmax, pstep, pdefault = PARAM_DEFS.get(name, (0, 255, 1, 0))
        current = self.current_params.get(name, pdefault)

        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(4)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(pmin, pmax)
        slider.setSingleStep(pstep)
        slider.setValue(int(current))
        slider.setMinimumWidth(120)

        spinbox = QSpinBox()
        spinbox.setRange(pmin, pmax)
        spinbox.setSingleStep(pstep)
        spinbox.setValue(int(current))

        slider.valueChanged.connect(
            lambda val, s=spinbox: self._on_slider_changed(val, s)
        )
        spinbox.valueChanged.connect(
            lambda val, s=slider: self._on_spinbox_changed(val, s)
        )

        row_layout.addWidget(slider, 1)
        row_layout.addWidget(spinbox)

        self._slider_widgets[name] = slider
        self._spinbox_widgets[name] = spinbox
        self.slider_layout.addRow(name, row)

    def _add_checkbox_row(self, name):
        current = self.current_params.get(name, 1)

        checkbox = QCheckBox()
        checkbox.setChecked(bool(current))
        checkbox.stateChanged.connect(self._on_checkbox_changed)

        self._checkbox_widgets[name] = checkbox
        self.slider_layout.addRow(name, checkbox)

    # ========================================================
    # Signal handlers
    # ========================================================

    def _on_slider_changed(self, value, spinbox):
        spinbox.blockSignals(True)
        spinbox.setValue(value)
        spinbox.blockSignals(False)
        self._debounce_refresh()

    def _on_spinbox_changed(self, value, slider):
        slider.blockSignals(True)
        slider.setValue(value)
        slider.blockSignals(False)
        self._debounce_refresh()

    def _on_checkbox_changed(self, state):
        self._debounce_refresh()

    def _debounce_refresh(self):
        if self._debounce_timer is not None:
            self._debounce_timer.stop()
        self._debounce_timer = QTimer.singleShot(150, self._refresh_preview)

    # ========================================================
    # Preview refresh
    # ========================================================

    def _set_image(self, label, bgr_image):
        if bgr_image is None or bgr_image.size == 0:
            label.clear()
            return

        if len(bgr_image.shape) == 2:
            rgb = cv2.cvtColor(bgr_image, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        h, w = rgb.shape[:2]
        qimage = QImage(rgb.data, w, h, w * 3, QImage.Format_RGB888)
        label.setPixmap(
            QPixmap.fromImage(qimage).scaled(
                label.width(), label.height(),
                Qt.KeepAspectRatio, Qt.SmoothTransformation,
            )
        )

    def _collect_params(self):
        params = {}
        for name in DEFAULT_PARAMS:
            if name in self._checkbox_widgets:
                params[name] = 1 if self._checkbox_widgets[name].isChecked() else 0
            elif name in self._spinbox_widgets:
                params[name] = self._spinbox_widgets[name].value()
            else:
                params[name] = self.current_params.get(name, 0)
        return params

    def _refresh_preview(self):
        params = self._collect_params()
        crop = self.original_crop.copy()

        try:
            mask, debug = segment_black_wires_white_bg(
                crop, params=params, return_debug=True
            )
        except Exception:
            return

        # Green-on-black mask display
        mask_rgb = np.zeros((crop.shape[0], crop.shape[1], 3), dtype=np.uint8)
        mask_rgb[mask > 0] = [0, 255, 0]

        # Overlay with yellow contours
        line_thick = params.get("line_thick", 2)
        overlay = draw_yellow_contours(crop, mask, thickness=line_thick)

        self._set_image(self.label_original, crop)
        self._set_image(self.label_mask, mask_rgb)
        self._set_image(self.label_overlay, overlay)

    # ========================================================
    # Save
    # ========================================================

    def _on_save(self):
        params = self._collect_params()

        save_dir = Path("config")
        save_dir.mkdir(exist_ok=True)

        save_path = save_dir / f"seg_params_{self.roi_id}.json"

        if save_path.exists():
            reply = QMessageBox.question(
                self,
                "Overwrite?",
                f"{save_path.name} already exists.\nOverwrite?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.No,
            )
            if reply != QMessageBox.Yes:
                return

        # Write all 22 keys in flat format
        full_output = DEFAULT_PARAMS.copy()
        full_output.update(params)

        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(full_output, f, ensure_ascii=False, indent=4)

        self.saved_path = str(save_path.resolve())
        self.accept()

    def get_saved_path(self):
        return self.saved_path