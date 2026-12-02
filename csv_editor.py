import csv
import json
import sys
from pathlib import Path

import cv2

from PySide6.QtCore import Qt, QRectF, Signal, QThread

from seg_tuner_dialog import SegTunerDialog
from modules.segmentation import load_params_json, resolve_params_path, validate_seg_params, get_default_seg_params_path
from PySide6.QtGui import QAction, QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsSimpleTextItem,
    QGraphicsView,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)


# ============================================================
# CSV Schema - giữ đúng thứ tự cột
# ============================================================

CSV_COLUMNS = [
    "roi_id",
    "camera",
    "model_name",
    "class_id",
    "class_name",
    "detect_x_min",
    "detect_y_min",
    "detect_x_max",
    "detect_y_max",
    "compare_x_min",
    "compare_y_min",
    "compare_x_max",
    "compare_y_max",
    "confidence",
    "check_mode",
    "min_count",
    "max_count",
    "keypoint_idx_1",
    "keypoint_idx_2",
    "expected_angle",
    "angle_tolerance",
    "width_min_mm",
    "width_max_mm",
    "aruco_marker_size_mm",
    "aruco_dict",
    "aruco_id",
    "require_aruco",
    "px_per_mm",
    "trim_fraction",
    "p_low",
    "p_high",
    "com_index",
    "seg_params_json",
    "fix_x1",
    "fix_y1",
    "fix_x2",
    "fix_y2",
    "model_path2",
    "class_id2",
    "length_min_mm",
    "length_max_mm",
    "bbox_area_min_mm2",
    "bbox_area_max_mm2",
]

CHECK_MODES = [
    "count",
    "fixed_length",
    "measure_thickness",
    "keypoint_angle",
    "bbox_area",
    "segmentation",
    "custom",
]

BOOL_VALUES = ["TRUE", "FALSE"]


# ============================================================
# Helpers
# ============================================================

def safe_text(value) -> str:
    if value is None:
        return ""
    return str(value).strip()


def parse_float(value):
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def parse_int(value):
    try:
        return int(float(str(value).strip()))
    except (ValueError, TypeError):
        return None


def normalize_bool(value) -> str:
    text = safe_text(value).upper()

    if text in ("1", "TRUE", "YES", "Y", "ON"):
        return "TRUE"

    if text in ("0", "FALSE", "NO", "N", "OFF", ""):
        return "FALSE"

    return text


def default_roi(roi_id: str, camera: str) -> dict:
    roi = {column: "" for column in CSV_COLUMNS}

    roi.update(
        {
            "roi_id": roi_id,
            "camera": camera or "CAM1",
            "confidence": "0.25",
            "check_mode": "count",
            "require_aruco": "FALSE",
            "aruco_dict": "DICT_4X4_50",
            "aruco_id": "0",
            "com_index": "1",
        }
    )

    return roi


ARUCO_DICT_MAP = {
    "DICT_4X4_50": cv2.aruco.DICT_4X4_50,
    "DICT_4X4_100": cv2.aruco.DICT_4X4_100,
    "DICT_4X4_250": cv2.aruco.DICT_4X4_250,
    "DICT_4X4_1000": cv2.aruco.DICT_4X4_1000,
    "DICT_5X5_50": cv2.aruco.DICT_5X5_50,
    "DICT_5X5_100": cv2.aruco.DICT_5X5_100,
    "DICT_5X5_250": cv2.aruco.DICT_5X5_250,
    "DICT_5X5_1000": cv2.aruco.DICT_5X5_1000,
    "DICT_6X6_50": cv2.aruco.DICT_6X6_50,
    "DICT_6X6_100": cv2.aruco.DICT_6X6_100,
    "DICT_6X6_250": cv2.aruco.DICT_6X6_250,
    "DICT_6X6_1000": cv2.aruco.DICT_6X6_1000,
    "DICT_7X7_50": cv2.aruco.DICT_7X7_50,
    "DICT_7X7_100": cv2.aruco.DICT_7X7_100,
    "DICT_7X7_250": cv2.aruco.DICT_7X7_250,
    "DICT_7X7_1000": cv2.aruco.DICT_7X7_1000,
    "DICT_ARUCO_ORIGINAL": cv2.aruco.DICT_ARUCO_ORIGINAL,
}


def detect_aruco_pixel_size(
    image_path: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    dict_name: str,
    aruco_id: int,
):
    img = cv2.imread(image_path)

    if img is None:
        return None

    roi_crop = img[y1:y2, x1:x2]
    gray = cv2.cvtColor(roi_crop, cv2.COLOR_BGR2GRAY)

    dict_key = ARUCO_DICT_MAP.get(dict_name)

    if dict_key is None:
        return None

    dictionary = cv2.aruco.getPredefinedDictionary(dict_key)
    parameters = cv2.aruco.DetectorParameters()
    detector = cv2.aruco.ArucoDetector(dictionary, parameters)

    corners, ids, _ = detector.detectMarkers(gray)

    if ids is None or len(ids) == 0:
        return None

    for idx, marker_id in enumerate(ids.flatten()):
        if marker_id == aruco_id:
            marker_corners = corners[idx][0]

            x_coords = marker_corners[:, 0]
            y_coords = marker_corners[:, 1]

            cx = x_coords.mean()
            cy = y_coords.mean()

            full_cx = cx + x1
            full_cy = cy + y1

            side_lengths = []
            num_corners = len(marker_corners)

            for i in range(num_corners):
                xa, ya = marker_corners[i]
                xb, yb = marker_corners[(i + 1) % num_corners]
                side = ((xb - xa) ** 2 + (yb - ya) ** 2) ** 0.5
                side_lengths.append(side)

            pixel_size = sum(side_lengths) / len(side_lengths)

            return {
                "pixel_size": pixel_size,
                "full_cx": full_cx,
                "full_cy": full_cy,
                "num_sides": len(side_lengths),
            }

    return None


def bbox_from_roi(roi: dict, prefix: str):
    """
    detect:
        detect_x_min, detect_y_min, detect_x_max, detect_y_max

    compare:
        compare_x_min, compare_y_min, compare_x_max, compare_y_max

    fix:
        fix_x1, fix_y1, fix_x2, fix_y2
    """

    if prefix in ("detect", "compare"):
        fields = [
            f"{prefix}_x_min",
            f"{prefix}_y_min",
            f"{prefix}_x_max",
            f"{prefix}_y_max",
        ]

    elif prefix == "fix":
        fields = [
            "fix_x1",
            "fix_y1",
            "fix_x2",
            "fix_y2",
        ]

    else:
        return None

    values = [parse_float(roi.get(field, "")) for field in fields]

    if any(value is None for value in values):
        return None

    return values[0], values[1], values[2], values[3]


def bbox_label(roi: dict, prefix: str) -> str:
    bbox = bbox_from_roi(roi, prefix)

    if bbox is None:
        return "-"

    x1, y1, x2, y2 = bbox
    return f"{int(x1)},{int(y1)} → {int(x2)},{int(y2)}"


# ============================================================
# YOLO worker thread
# ============================================================

class YoloWorker(QThread):
    completed = Signal(list)
    failed = Signal(str)

    def __init__(self, model_path: str, image_path: str, crop_roi: tuple = None):
        super().__init__()
        self.model_path = model_path
        self.image_path = image_path
        self.crop_roi = crop_roi

    def run(self):
        try:
            from ultralytics import YOLO

            import cv2

            img = cv2.imread(self.image_path)

            if img is None:
                self.failed.emit("Không thể đọc ảnh.")
                return

            offset_x = 0
            offset_y = 0

            if self.crop_roi is not None:
                x1, y1, x2, y2 = self.crop_roi
                img = img[y1:y2, x1:x2]
                offset_x = x1
                offset_y = y1

            model = YOLO(self.model_path)
            results = model(img, verbose=False)

            detections = []

            for result in results:
                names = result.names

                if result.boxes is None:
                    continue

                for box in result.boxes:
                    xyxy = box.xyxy[0].tolist()
                    confidence = float(box.conf[0].item())
                    class_id = int(box.cls[0].item())

                    if isinstance(names, dict):
                        class_name = str(names.get(class_id, class_id))
                    else:
                        class_name = str(names[class_id])

                    detections.append(
                        {
                            "x1": float(xyxy[0]) + offset_x,
                            "y1": float(xyxy[1]) + offset_y,
                            "x2": float(xyxy[2]) + offset_x,
                            "y2": float(xyxy[3]) + offset_y,
                            "confidence": confidence,
                            "class_id": class_id,
                            "class_name": class_name,
                        }
                    )

            self.completed.emit(detections)

        except Exception as exc:
            self.failed.emit(str(exc))


# ============================================================
# Canvas hiển thị ảnh + ROI
# ============================================================

class ImageRoiView(QGraphicsView):
    roi_drawn = Signal(str, int, int, int, int)
    roi_selected = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)

        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)

        self.image_item = None
        self.image_width = 0
        self.image_height = 0

        self.draw_mode = None
        self.start_point = None
        self.rubber_band = None

        self.roi_items = []
        self.preview_items = []

        self.is_setting_rois = False

        self.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        self.setDragMode(QGraphicsView.DragMode.NoDrag)

        self.setTransformationAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )
        self.setResizeAnchor(
            QGraphicsView.ViewportAnchor.AnchorUnderMouse
        )

        self.scene.selectionChanged.connect(
            self._on_scene_selection_changed
        )

    def clear_all(self):
        self.scene.clear()

        self.image_item = None
        self.image_width = 0
        self.image_height = 0

        self.roi_items = []
        self.preview_items = []

    def load_image(self, image_path: str) -> bool:
        image = QImage(image_path)

        if image.isNull():
            return False

        self.clear_all()

        pixmap = QPixmap.fromImage(image)

        self.image_item = QGraphicsPixmapItem(pixmap)
        self.image_item.setZValue(0)

        self.scene.addItem(self.image_item)

        self.image_width = image.width()
        self.image_height = image.height()

        self.scene.setSceneRect(
            QRectF(0, 0, self.image_width, self.image_height)
        )

        self.fit_image()
        return True

    def fit_image(self):
        if self.image_item is not None:
            self.fitInView(
                self.scene.sceneRect(),
                Qt.AspectRatioMode.KeepAspectRatio,
            )

    def set_draw_mode(self, mode):
        self.draw_mode = mode

        if mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
        else:
            self.setCursor(Qt.CursorShape.ArrowCursor)

    def clear_preview(self):
        for item in self.preview_items:
            self.scene.removeItem(item)

        self.preview_items = []

    def set_preview_detections(self, detections: list):
        self.clear_preview()

        pen = QPen(QColor("#00d26a"), 2, Qt.PenStyle.DashLine)

        for det in detections:
            x1 = det["x1"]
            y1 = det["y1"]
            x2 = det["x2"]
            y2 = det["y2"]

            rect = QGraphicsRectItem(
                QRectF(x1, y1, x2 - x1, y2 - y1)
            )
            rect.setPen(pen)
            rect.setZValue(5)

            text = QGraphicsSimpleTextItem(
                f'{det["class_name"]} {det["confidence"]:.2f}'
            )
            text.setBrush(QColor("#00d26a"))
            text.setPos(x1, max(0, y1 - 18))
            text.setZValue(6)

            self.scene.addItem(rect)
            self.scene.addItem(text)

            self.preview_items.extend([rect, text])

    def set_rois(self, rois: list, selected_roi_id):
        self.is_setting_rois = True

        try:
            for item in self.roi_items:
                self.scene.removeItem(item)

            self.roi_items = []

            if self.image_item is None:
                return

            for roi in rois:
                roi_id = roi.get("roi_id", "")
                is_selected = roi_id == selected_roi_id

                # Detect ROI - đỏ
                self._add_roi_box(
                    roi=roi,
                    prefix="detect",
                    color=QColor("#ff3b30"),
                    line_style=Qt.PenStyle.SolidLine,
                    label_prefix="D",
                    is_selected=is_selected,
                )

                # Compare ROI - vàng
                self._add_roi_box(
                    roi=roi,
                    prefix="compare",
                    color=QColor("#ffc107"),
                    line_style=Qt.PenStyle.DashLine,
                    label_prefix="C",
                    is_selected=is_selected,
                )

                # Fix ROI - cyan
                self._add_roi_box(
                    roi=roi,
                    prefix="fix",
                    color=QColor("#00bcd4"),
                    line_style=Qt.PenStyle.DashDotLine,
                    label_prefix="F",
                    is_selected=is_selected,
                )

        finally:
            self.is_setting_rois = False

    def _add_roi_box(
        self,
        roi: dict,
        prefix: str,
        color: QColor,
        line_style: Qt.PenStyle,
        label_prefix: str,
        is_selected: bool,
    ):
        bbox = bbox_from_roi(roi, prefix)

        if bbox is None:
            return

        x1, y1, x2, y2 = bbox

        if x2 <= x1 or y2 <= y1:
            return

        pen_width = 4 if is_selected else 2
        pen = QPen(color, pen_width, line_style)

        rect_item = QGraphicsRectItem(
            QRectF(x1, y1, x2 - x1, y2 - y1)
        )

        rect_item.setPen(pen)
        rect_item.setBrush(Qt.BrushStyle.NoBrush)
        rect_item.setZValue(10)

        rect_item.setData(0, roi.get("roi_id", ""))
        rect_item.setFlag(
            QGraphicsItem.GraphicsItemFlag.ItemIsSelectable,
            True,
        )

        label = QGraphicsSimpleTextItem(
            f"{label_prefix}: {roi.get('roi_id', '')}"
        )
        label.setBrush(color)
        label.setPos(x1 + 3, y1 + 3)
        label.setZValue(11)

        self.scene.addItem(rect_item)
        self.scene.addItem(label)

        self.roi_items.extend([rect_item, label])

    def _clamp_to_image(self, point):
        x = min(max(point.x(), 0), self.image_width)
        y = min(max(point.y(), 0), self.image_height)

        return x, y

    def mousePressEvent(self, event):
        if (
            self.draw_mode
            and event.button() == Qt.MouseButton.LeftButton
            and self.image_item is not None
        ):
            scene_point = self.mapToScene(event.position().toPoint())
            x, y = self._clamp_to_image(scene_point)

            self.start_point = (x, y)

            if self.rubber_band is not None:
                self.scene.removeItem(self.rubber_band)

            pen = QPen(
                QColor("#1e90ff"),
                2,
                Qt.PenStyle.DashLine,
            )

            self.rubber_band = QGraphicsRectItem(
                QRectF(x, y, 1, 1)
            )
            self.rubber_band.setPen(pen)
            self.rubber_band.setZValue(100)

            self.scene.addItem(self.rubber_band)

            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if (
            self.draw_mode
            and self.start_point is not None
            and self.rubber_band is not None
        ):
            scene_point = self.mapToScene(event.position().toPoint())
            x, y = self._clamp_to_image(scene_point)

            x0, y0 = self.start_point

            rect = QRectF(x0, y0, x - x0, y - y0).normalized()
            self.rubber_band.setRect(rect)

            event.accept()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if (
            self.draw_mode
            and self.start_point is not None
            and event.button() == Qt.MouseButton.LeftButton
        ):
            scene_point = self.mapToScene(event.position().toPoint())
            x, y = self._clamp_to_image(scene_point)

            x0, y0 = self.start_point

            if self.rubber_band is not None:
                self.scene.removeItem(self.rubber_band)
                self.rubber_band = None

            self.start_point = None

            x1 = int(round(min(x0, x)))
            y1 = int(round(min(y0, y)))
            x2 = int(round(max(x0, x)))
            y2 = int(round(max(y0, y)))

            if x2 - x1 >= 2 and y2 - y1 >= 2:
                self.roi_drawn.emit(
                    self.draw_mode,
                    x1,
                    y1,
                    x2,
                    y2,
                )

            event.accept()
            return

        super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        if event.angleDelta().y() > 0:
            self.scale(1.15, 1.15)
        else:
            self.scale(1 / 1.15, 1 / 1.15)

    def _on_scene_selection_changed(self):
        if self.is_setting_rois:
            return

        for item in self.scene.selectedItems():
            roi_id = item.data(0)

            if roi_id:
                self.roi_selected.emit(str(roi_id))
                return


# ============================================================
# Main Window
# ============================================================

class RoiInspectorMainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Industrial ROI CSV Editor")
        self.resize(1800, 980)

        self.image_path = ""
        self.rois = []
        self.models = []
        self.current_roi_id = None
        self.worker = None

        self.form_widgets = {}
        self.seg_params_browse_button = None
        self.seg_params_tune_button = None

        self._build_ui()
        self._create_toolbar()
        self._update_model_combo()
        self._update_status()

    # ========================================================
    # UI
    # ========================================================

    def _build_ui(self):
        self.setStatusBar(QStatusBar(self))

        central = QWidget()
        self.setCentralWidget(central)

        root_layout = QHBoxLayout(central)
        root_layout.setContentsMargins(6, 6, 6, 6)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root_layout.addWidget(splitter)

        # Tạo canvas trước khi tạo action group.
        self.image_view = ImageRoiView()
        self.image_view.roi_drawn.connect(self._on_roi_drawn)
        self.image_view.roi_selected.connect(self.select_roi)

        # ---------------- Left Panel ----------------
        left_widget = QWidget()
        left_widget.setMinimumWidth(390)

        left_layout = QVBoxLayout(left_widget)

        left_layout.addWidget(self._create_project_group())
        left_layout.addWidget(self._create_model_group())
        left_layout.addWidget(self._create_roi_actions_group())
        left_layout.addWidget(self._create_roi_table_group())

        splitter.addWidget(left_widget)

        # ---------------- Canvas ----------------
        splitter.addWidget(self.image_view)

        # ---------------- Inspector ----------------
        splitter.addWidget(self._create_property_panel())

        splitter.setSizes([440, 880, 490])

    def _create_project_group(self):
        group = QGroupBox("Project / Camera")
        layout = QGridLayout(group)

        layout.addWidget(QLabel("Camera:"), 0, 0)

        self.camera_edit = QLineEdit("CAM1")
        self.camera_edit.setPlaceholderText("Ví dụ: CAM1")
        layout.addWidget(self.camera_edit, 0, 1)

        self.btn_import_image = QPushButton("Import ảnh...")
        self.btn_import_image.clicked.connect(self.import_image)
        layout.addWidget(self.btn_import_image, 1, 0, 1, 2)

        self.image_info_label = QLabel("Chưa có ảnh")
        self.image_info_label.setWordWrap(True)
        layout.addWidget(self.image_info_label, 2, 0, 1, 2)

        return group

    def _create_model_group(self):
        group = QGroupBox("Model và Class")
        layout = QGridLayout(group)

        layout.addWidget(QLabel("Model:"), 0, 0)

        self.model_combo = QComboBox()
        self.model_combo.currentIndexChanged.connect(
            self._on_model_changed
        )
        layout.addWidget(self.model_combo, 0, 1)

        self.btn_add_model = QPushButton("Import model...")
        self.btn_add_model.clicked.connect(self.import_model)
        layout.addWidget(self.btn_add_model, 1, 0, 1, 2)

        self.btn_reload_classes = QPushButton(
            "Đọc lại class từ model"
        )
        self.btn_reload_classes.clicked.connect(
            self.reload_classes_from_selected_model
        )
        layout.addWidget(self.btn_reload_classes, 2, 0, 1, 2)

        layout.addWidget(QLabel("Class:"), 3, 0)

        self.class_combo = QComboBox()
        layout.addWidget(self.class_combo, 3, 1)

        self.btn_add_class = QPushButton("Thêm class thủ công...")
        self.btn_add_class.clicked.connect(self.add_manual_class)
        layout.addWidget(self.btn_add_class, 4, 0, 1, 2)

        self.btn_apply_model_class = QPushButton(
            "Áp dụng model/class cho ROI đang chọn"
        )
        self.btn_apply_model_class.clicked.connect(
            self.apply_model_class_to_roi
        )
        layout.addWidget(self.btn_apply_model_class, 5, 0, 1, 2)

        return group

    def _create_roi_actions_group(self):
        group = QGroupBox("ROI Actions")
        layout = QGridLayout(group)

        layout.addWidget(QLabel("Mode ROI mới:"), 0, 0)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(CHECK_MODES)
        layout.addWidget(self.mode_combo, 0, 1)

        self.btn_new_roi = QPushButton("Tạo ROI mới")
        self.btn_new_roi.clicked.connect(self.create_new_roi)
        layout.addWidget(self.btn_new_roi, 1, 0, 1, 2)

        self.btn_draw_detect = QPushButton("Vẽ Detect ROI")
        self.btn_draw_detect.clicked.connect(
            lambda: self.activate_draw_mode("detect")
        )
        layout.addWidget(self.btn_draw_detect, 2, 0)

        self.btn_draw_compare = QPushButton("Vẽ Compare ROI")
        self.btn_draw_compare.clicked.connect(
            lambda: self.activate_draw_mode("compare")
        )
        layout.addWidget(self.btn_draw_compare, 2, 1)

        self.btn_draw_fix = QPushButton("Vẽ Fix ROI")
        self.btn_draw_fix.clicked.connect(
            lambda: self.activate_draw_mode("fix")
        )
        layout.addWidget(self.btn_draw_fix, 3, 0)

        self.btn_draw_aruco = QPushButton("Vẽ Aruco ROI")
        self.btn_draw_aruco.clicked.connect(
            lambda: self.activate_draw_mode("aruco")
        )
        layout.addWidget(self.btn_draw_aruco, 3, 1)

        self.btn_delete_roi = QPushButton("Xóa ROI đang chọn")
        self.btn_delete_roi.clicked.connect(self.delete_current_roi)
        layout.addWidget(self.btn_delete_roi, 4, 0, 1, 2)

        self.btn_preview = QPushButton("YOLO Preview")
        self.btn_preview.clicked.connect(self.run_yolo_preview)
        layout.addWidget(self.btn_preview, 5, 0, 1, 2)

        self.btn_fit = QPushButton("Fit ảnh")
        self.btn_fit.clicked.connect(self.image_view.fit_image)
        layout.addWidget(self.btn_fit, 6, 0, 1, 2)

        return group

    def _create_roi_table_group(self):
        group = QGroupBox("Danh sách ROI")
        layout = QVBoxLayout(group)

        self.roi_table = QTableWidget(0, 7)
        self.roi_table.setHorizontalHeaderLabels(
            [
                "ROI ID",
                "Mode",
                "Model",
                "Class",
                "Detect ROI",
                "Compare ROI",
                "Fix ROI",
            ]
        )

        self.roi_table.setSelectionBehavior(
            QTableWidget.SelectionBehavior.SelectRows
        )
        self.roi_table.setSelectionMode(
            QTableWidget.SelectionMode.SingleSelection
        )
        self.roi_table.setEditTriggers(
            QTableWidget.EditTrigger.NoEditTriggers
        )

        self.roi_table.itemSelectionChanged.connect(
            self._on_table_selection_changed
        )

        header = self.roi_table.horizontalHeader()
        header.setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        header.setStretchLastSection(True)

        layout.addWidget(self.roi_table)

        return group

    def _create_property_panel(self):
        panel = QGroupBox("ROI Property Inspector")
        panel_layout = QVBoxLayout(panel)

        self.current_roi_label = QLabel("Chưa chọn ROI")
        self.current_roi_label.setStyleSheet(
            "font-weight: bold; color: #1d4ed8;"
        )

        panel_layout.addWidget(self.current_roi_label)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)

        form_widget = QWidget()
        self.form_layout = QFormLayout(form_widget)

        self.form_layout.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )

        for column in CSV_COLUMNS:
            if column == "check_mode":
                widget = QComboBox()
                widget.addItems(CHECK_MODES)
                widget.setEnabled(False)

                self.form_widgets[column] = widget
                self.form_layout.addRow(column, widget)

            elif column == "require_aruco":
                widget = QComboBox()
                widget.addItems(BOOL_VALUES)
                widget.setEnabled(False)

                self.form_widgets[column] = widget
                self.form_layout.addRow(column, widget)

            elif column == "seg_params_json":
                path_edit = QLineEdit()
                path_edit.setEnabled(False)

                path_edit.setPlaceholderText(
                    "JSON: Legacy hoặc Color HSV/RGB..."
                )

                browse_button = QPushButton("Chọn...")
                browse_button.setEnabled(False)
                browse_button.clicked.connect(
                    self.browse_seg_params_json
                )

                tune_button = QPushButton("Tune HSV/RGB...")
                tune_button.setEnabled(False)
                tune_button.clicked.connect(self.open_seg_tuner)

                row_widget = QWidget()
                row_layout = QHBoxLayout(row_widget)

                row_layout.setContentsMargins(0, 0, 0, 0)
                row_layout.setSpacing(4)

                row_layout.addWidget(path_edit)
                row_layout.addWidget(browse_button)
                row_layout.addWidget(tune_button)

                self.form_widgets[column] = path_edit
                self.seg_params_browse_button = browse_button
                self.seg_params_tune_button = tune_button

                self.form_layout.addRow(column, row_widget)

            else:
                widget = QLineEdit()
                widget.setEnabled(False)

                self.form_widgets[column] = widget
                self.form_layout.addRow(column, widget)

        scroll.setWidget(form_widget)
        panel_layout.addWidget(scroll)

        buttons_layout = QHBoxLayout()

        self.btn_apply_properties = QPushButton("Áp dụng thay đổi")
        self.btn_apply_properties.clicked.connect(
            self.apply_property_form
        )

        self.btn_validate = QPushButton("Kiểm tra dữ liệu")
        self.btn_validate.clicked.connect(
            self.show_validation_result
        )

        buttons_layout.addWidget(self.btn_apply_properties)
        buttons_layout.addWidget(self.btn_validate)

        panel_layout.addLayout(buttons_layout)

        return panel

    def _create_toolbar(self):
        toolbar = QToolBar("Toolbar")
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        action_import_image = QAction("Import ảnh", self)
        action_import_image.triggered.connect(self.import_image)

        action_import_csv = QAction("Import CSV", self)
        action_import_csv.triggered.connect(self.import_csv)

        action_export_csv = QAction("Export CSV", self)
        action_export_csv.triggered.connect(self.export_csv)

        action_open_project = QAction("Mở Project", self)
        action_open_project.triggered.connect(self.open_project)

        action_save_project = QAction("Lưu Project", self)
        action_save_project.triggered.connect(self.save_project)

        action_clear_preview = QAction("Xóa YOLO Preview", self)
        action_clear_preview.triggered.connect(
            self.image_view.clear_preview
        )

        toolbar.addAction(action_import_image)
        toolbar.addAction(action_import_csv)
        toolbar.addAction(action_export_csv)

        toolbar.addSeparator()

        toolbar.addAction(action_open_project)
        toolbar.addAction(action_save_project)

        toolbar.addSeparator()

        toolbar.addAction(action_clear_preview)

    # ========================================================
    # Model and class management
    # ========================================================

    def get_model_by_name(self, model_name: str):
        for model in self.models:
            if safe_text(model.get("name", "")) == model_name:
                return model

        return None

    def _update_model_combo(self):
        current_model_name = safe_text(self.model_combo.currentData())

        self.model_combo.blockSignals(True)
        self.model_combo.clear()

        self.model_combo.addItem("-- Không chọn model --", "")

        for model in self.models:
            model_name = safe_text(model.get("name", ""))

            if model_name:
                self.model_combo.addItem(model_name, model_name)

        selected_index = 0

        for index in range(self.model_combo.count()):
            if self.model_combo.itemData(index) == current_model_name:
                selected_index = index
                break

        self.model_combo.setCurrentIndex(selected_index)
        self.model_combo.blockSignals(False)

        self._on_model_changed()

    def _on_model_changed(self):
        model_name = safe_text(self.model_combo.currentData())
        model = self.get_model_by_name(model_name)

        self.class_combo.clear()

        if model is None:
            self.class_combo.addItem("-- Không chọn class --", None)
            return

        classes = model.get("classes", [])

        if not classes:
            self.class_combo.addItem(
                "-- Model chưa có class --",
                None,
            )
            return

        for class_info in classes:
            class_id = safe_text(class_info.get("id", ""))
            class_name = safe_text(class_info.get("name", ""))

            self.class_combo.addItem(
                f"{class_id}: {class_name}",
                {
                    "id": class_id,
                    "name": class_name,
                },
            )

    def normalize_model_classes(self, names) -> list:
        """
        Chuẩn hóa metadata class từ YOLO.

        Hỗ trợ:
            {0: "clamps", 1: "day_tran"}
            {"0": "clamps", "1": "day_tran"}
            ["clamps", "day_tran"]
        """

        if not names:
            return []

        classes = []

        if isinstance(names, dict):
            def sort_key(item):
                class_id = item[0]

                try:
                    return 0, int(class_id)
                except (ValueError, TypeError):
                    return 1, str(class_id)

            for class_id, class_name in sorted(
                names.items(),
                key=sort_key,
            ):
                classes.append(
                    {
                        "id": str(class_id),
                        "name": str(class_name),
                    }
                )

        elif isinstance(names, (list, tuple)):
            for class_id, class_name in enumerate(names):
                classes.append(
                    {
                        "id": str(class_id),
                        "name": str(class_name),
                    }
                )

        return classes

    def load_classes_from_yolo_model(self, model_path: str) -> list:
        """
        Đọc class chuẩn từ metadata model YOLO.

        Kiểm tra lần lượt:
            model.names
            model.model.names
            model.model.yaml["names"]
        """

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Chưa cài ultralytics.\n"
                "Hãy chạy: pip install ultralytics"
            ) from exc

        model = YOLO(model_path)

        candidates = []

        # Thường là nguồn chính.
        candidates.append(getattr(model, "names", None))

        inner_model = getattr(model, "model", None)

        if inner_model is not None:
            candidates.append(getattr(inner_model, "names", None))

            model_yaml = getattr(inner_model, "yaml", None)

            if isinstance(model_yaml, dict):
                candidates.append(model_yaml.get("names"))

        for names in candidates:
            classes = self.normalize_model_classes(names)

            if classes:
                return classes

        raise RuntimeError(
            "Không tìm thấy metadata class names trong model.\n\n"
            "Model cần chứa metadata class, ví dụ:\n"
            "{0: 'clamps', 1: 'day_tran'}"
        )

    def import_model(self):
        model_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn model YOLO",
            "",
            "YOLO Model (*.pt *.onnx *.engine *.torchscript);;All files (*.*)",
        )

        if not model_path:
            return

        default_name = Path(model_path).stem

        model_name, ok = QInputDialog.getText(
            self,
            "Tên model",
            "Tên hiển thị model:",
            text=default_name,
        )

        if not ok or not model_name.strip():
            return

        model_name = model_name.strip()

        try:
            classes = self.load_classes_from_yolo_model(model_path)

        except Exception as exc:
            answer = QMessageBox.question(
                self,
                "Không đọc được class từ model",
                "Không thể đọc metadata class chuẩn từ model.\n\n"
                f"Chi tiết:\n{exc}\n\n"
                "Bạn vẫn muốn thêm model này và nhập class thủ công?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

            classes = []

        existing_model = self.get_model_by_name(model_name)

        if existing_model is not None:
            existing_model["path"] = model_path
            existing_model["classes"] = classes

        else:
            self.models.append(
                {
                    "name": model_name,
                    "path": model_path,
                    "classes": classes,
                }
            )

        self._update_model_combo()

        for index in range(self.model_combo.count()):
            if self.model_combo.itemData(index) == model_name:
                self.model_combo.setCurrentIndex(index)
                break

        if classes:
            QMessageBox.information(
                self,
                "Import model thành công",
                f"Model: {model_name}\n"
                f"Đã đọc {len(classes)} class từ model.",
            )

    def reload_classes_from_selected_model(self):
        model_name = safe_text(self.model_combo.currentData())

        if not model_name:
            QMessageBox.warning(
                self,
                "Chưa chọn model",
                "Hãy chọn model trước.",
            )
            return

        model = self.get_model_by_name(model_name)

        if model is None:
            QMessageBox.warning(
                self,
                "Không tìm thấy model",
                "Không tìm thấy model trong project.",
            )
            return

        model_path = safe_text(model.get("path", ""))

        if not model_path or not Path(model_path).exists():
            QMessageBox.warning(
                self,
                "Không tìm thấy model",
                "Đường dẫn model không hợp lệ.\n"
                "Hãy import model lại.",
            )
            return

        try:
            classes = self.load_classes_from_yolo_model(model_path)

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Đọc class thất bại",
                str(exc),
            )
            return

        model["classes"] = classes

        self._on_model_changed()

        QMessageBox.information(
            self,
            "Đọc class thành công",
            f"Đã load {len(classes)} class từ model:\n{model_name}",
        )

    def add_manual_class(self):
        model_name = safe_text(self.model_combo.currentData())

        if not model_name:
            QMessageBox.warning(
                self,
                "Chưa chọn model",
                "Hãy import hoặc chọn model trước.",
            )
            return

        class_id, ok = QInputDialog.getText(
            self,
            "Class ID",
            "Nhập Class ID:",
        )

        if not ok or not class_id.strip():
            return

        class_name, ok = QInputDialog.getText(
            self,
            "Class Name",
            "Nhập Class Name:",
        )

        if not ok or not class_name.strip():
            return

        model = self.get_model_by_name(model_name)

        updated = False

        for class_info in model["classes"]:
            if safe_text(class_info.get("id", "")) == class_id.strip():
                class_info["name"] = class_name.strip()
                updated = True
                break

        if not updated:
            model["classes"].append(
                {
                    "id": class_id.strip(),
                    "name": class_name.strip(),
                }
            )

        self._on_model_changed()

    def selected_model_and_class(self):
        model_name = safe_text(self.model_combo.currentData())
        class_data = self.class_combo.currentData()

        class_id = ""
        class_name = ""

        if isinstance(class_data, dict):
            class_id = safe_text(class_data.get("id", ""))
            class_name = safe_text(class_data.get("name", ""))

        return model_name, class_id, class_name

    def apply_model_class_to_roi(self):
        roi = self.current_roi()

        if roi is None:
            QMessageBox.warning(
                self,
                "Chưa chọn ROI",
                "Hãy tạo hoặc chọn ROI trước.",
            )
            return

        model_name, class_id, class_name = self.selected_model_and_class()

        roi["model_name"] = model_name
        roi["class_id"] = class_id
        roi["class_name"] = class_name

        self._refresh_all()

    # ========================================================
    # ROI management
    # ========================================================

    def generate_roi_id(self):
        existing_ids = {
            safe_text(roi.get("roi_id", ""))
            for roi in self.rois
        }

        index = 1

        while True:
            roi_id = f"roi_{index:03d}"

            if roi_id not in existing_ids:
                return roi_id

            index += 1

    def current_roi(self):
        if not self.current_roi_id:
            return None

        for roi in self.rois:
            if roi.get("roi_id", "") == self.current_roi_id:
                return roi

        return None

    def create_new_roi(self):
        roi_id = self.generate_roi_id()
        camera = self.camera_edit.text().strip() or "CAM1"

        roi = default_roi(roi_id, camera)

        model_name, class_id, class_name = self.selected_model_and_class()

        roi["model_name"] = model_name
        roi["class_id"] = class_id
        roi["class_name"] = class_name
        roi["check_mode"] = self.mode_combo.currentText()

        self.rois.append(roi)
        self.current_roi_id = roi_id

        self._refresh_all()

    def delete_current_roi(self):
        roi = self.current_roi()

        if roi is None:
            return

        answer = QMessageBox.question(
            self,
            "Xóa ROI",
            f"Bạn có chắc muốn xóa ROI '{roi.get('roi_id', '')}'?",
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No,
        )

        if answer != QMessageBox.StandardButton.Yes:
            return

        self.rois = [
            item
            for item in self.rois
            if item.get("roi_id", "") != self.current_roi_id
        ]

        if self.rois:
            self.current_roi_id = self.rois[0].get("roi_id", "")
        else:
            self.current_roi_id = None

        self._refresh_all()

    def activate_draw_mode(self, mode: str):
        if self.image_view.image_item is None:
            QMessageBox.warning(
                self,
                "Chưa có ảnh",
                "Hãy import ảnh trước khi vẽ ROI.",
            )
            return

        if self.current_roi() is None:
            self.create_new_roi()

        self.image_view.set_draw_mode(mode)

        labels = {
            "detect": "Detect ROI",
            "compare": "Compare ROI",
            "fix": "Fix ROI",
            "aruco": "ArUco ROI",
        }

        self.statusBar().showMessage(
            f"Đang vẽ {labels.get(mode, mode)}. "
            "Kéo chuột trên ảnh để tạo vùng.",
            5000,
        )

    def _on_roi_drawn(
        self,
        mode: str,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ):
        roi = self.current_roi()

        if roi is None:
            self.create_new_roi()
            roi = self.current_roi()

        if mode == "detect":
            roi["detect_x_min"] = str(x1)
            roi["detect_y_min"] = str(y1)
            roi["detect_x_max"] = str(x2)
            roi["detect_y_max"] = str(y2)

            # Nếu chưa có Compare ROI thì copy Detect ROI.
            if bbox_from_roi(roi, "compare") is None:
                roi["compare_x_min"] = str(x1)
                roi["compare_y_min"] = str(y1)
                roi["compare_x_max"] = str(x2)
                roi["compare_y_max"] = str(y2)

        elif mode == "compare":
            roi["compare_x_min"] = str(x1)
            roi["compare_y_min"] = str(y1)
            roi["compare_x_max"] = str(x2)
            roi["compare_y_max"] = str(y2)

        elif mode == "fix":
            roi["fix_x1"] = str(x1)
            roi["fix_y1"] = str(y1)
            roi["fix_x2"] = str(x2)
            roi["fix_y2"] = str(y2)

        elif mode == "aruco":
            roi["fix_x1"] = str(x1)
            roi["fix_y1"] = str(y1)
            roi["fix_x2"] = str(x2)
            roi["fix_y2"] = str(y2)

            aruco_size_mm = parse_float(
                roi.get("aruco_marker_size_mm", "")
            )

            if not aruco_size_mm or aruco_size_mm <= 0:
                size_str, ok = QInputDialog.getText(
                    self,
                    "Kích thước ArUco marker",
                    "Nhập kích thước ArUco marker (mm):\n"
                    "(Ví dụ: 50)",
                    text=safe_text(
                        roi.get("aruco_marker_size_mm", "50")
                    ),
                )

                if ok and size_str.strip():
                    aruco_size_mm = parse_float(size_str)

                    if aruco_size_mm and aruco_size_mm > 0:
                        roi["aruco_marker_size_mm"] = str(
                            aruco_size_mm
                        )

            if aruco_size_mm and aruco_size_mm > 0:
                dict_name = safe_text(
                    roi.get("aruco_dict", "DICT_4X4_50")
                )
                aruco_id = parse_int(roi.get("aruco_id", "0"))

                if aruco_id is None:
                    aruco_id = 0

                result = detect_aruco_pixel_size(
                    self.image_path,
                    x1,
                    y1,
                    x2,
                    y2,
                    dict_name,
                    aruco_id,
                )

                if result is not None:
                    px_per_mm = (
                        result["pixel_size"] / aruco_size_mm
                    )
                    roi["px_per_mm"] = f"{px_per_mm:.4f}"

                    self.statusBar().showMessage(
                        f"px_per_mm = {px_per_mm:.4f} "
                        f"(marker pixel: {result['pixel_size']:.1f}px, "
                        f"size: {aruco_size_mm}mm, "
                        f"center: ({result['full_cx']:.0f}, "
                        f"{result['full_cy']:.0f}))",
                        8000,
                    )
                else:
                    QMessageBox.warning(
                        self,
                        "Không phát hiện ArUco",
                        "Không tìm thấy ArUco marker khớp "
                        f"(dict: {dict_name}, id: {aruco_id}) "
                        "trong vùng đã chọn.\n\n"
                        "Kiểm tra:\n"
                        "• aruco_dict và aruco_id trong Property Inspector\n"
                        "• ROI bao quanh toàn bộ marker",
                    )

        self.image_view.set_draw_mode(None)
        self._refresh_all()

    def select_roi(self, roi_id: str):
        roi_ids = {
            roi.get("roi_id", "")
            for roi in self.rois
        }

        if roi_id not in roi_ids:
            return

        self.current_roi_id = roi_id

        self._refresh_table_selection()
        self._refresh_property_form()
        self.image_view.set_rois(self.rois, self.current_roi_id)

        self._update_status()

    # ========================================================
    # Property Inspector
    # ========================================================

    def _refresh_property_form(self):
        roi = self.current_roi()

        if roi is None:
            self.current_roi_label.setText("Chưa chọn ROI")

            for widget in self.form_widgets.values():
                widget.setEnabled(False)

                if isinstance(widget, QComboBox):
                    widget.setCurrentIndex(0)
                else:
                    widget.clear()

            if self.seg_params_browse_button is not None:
                self.seg_params_browse_button.setEnabled(False)

            if self.seg_params_tune_button is not None:
                self.seg_params_tune_button.setEnabled(False)

            return

        self.current_roi_label.setText(
            f"ROI đang chọn: {roi.get('roi_id', '')}"
        )

        for column, widget in self.form_widgets.items():
            value = safe_text(roi.get(column, ""))

            widget.setEnabled(True)

            if isinstance(widget, QComboBox):
                index = widget.findText(value)

                if index >= 0:
                    widget.setCurrentIndex(index)
                else:
                    widget.setCurrentIndex(0)

            else:
                widget.setText(value)

        if self.seg_params_browse_button is not None:
            self.seg_params_browse_button.setEnabled(True)

        if self.seg_params_tune_button is not None:
            self.seg_params_tune_button.setEnabled(True)

    def open_seg_tuner(self):
        roi = self.current_roi()

        if roi is None:
            QMessageBox.warning(
                self,
                "Chưa chọn ROI",
                "Hãy chọn ROI trước khi mở Tuner.",
            )
            return

        if not self.image_path:
            QMessageBox.warning(
                self,
                "Chưa có ảnh",
                "Hãy import ảnh trước khi mở Tuner.",
            )
            return

        detect_bbox = bbox_from_roi(roi, "detect")

        if detect_bbox is None:
            QMessageBox.warning(
                self,
                "Thiếu Detect ROI",
                "ROI chưa có detect bounds. Vẽ detect ROI trước.",
            )
            return

        # Use the edited path, not a stale row value. Never silently reset bad JSON.
        current_path = safe_text(self.form_widgets["seg_params_json"].text())
        initial_params = None
        resolved_path = None
        try:
            if current_path:
                resolved_path = resolve_params_path(current_path, getattr(self, "_imported_csv_path", None))
                if not Path(resolved_path).is_file():
                    raise FileNotFoundError(f"Không tìm thấy SegParams: {current_path}")
                initial_params = load_params_json(resolved_path)
            else:
                default_path = resolve_params_path(get_default_seg_params_path())
                initial_params = load_params_json(default_path)
            dialog = SegTunerDialog(
                parent=self,
                image_path=self.image_path,
                detect_roi=detect_bbox,
                roi_id=roi.get("roi_id", "unknown"),
                initial_params=initial_params,
                params_path=resolved_path,
                save_dir=str(Path(getattr(self, "_imported_csv_path", "")).parent / "seg_params")
                         if getattr(self, "_imported_csv_path", None) else "config",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Không mở được SegParams Tuner", str(exc))
            return

        if dialog.exec() == QDialog.Accepted:
            saved_path = dialog.get_saved_path()

            if saved_path:
                project_root = Path.cwd().resolve()

                try:
                    stored_path = Path(saved_path).resolve().relative_to(
                        project_root
                    ).as_posix()
                except ValueError:
                    stored_path = Path(saved_path).resolve().as_posix()

                roi["seg_params_json"] = stored_path
                self.form_widgets["seg_params_json"].setText(stored_path)

                self._refresh_table()
                self._refresh_property_form()

                self.statusBar().showMessage(
                    f"Đã gán seg_params_json: {stored_path}",
                    5000,
                )

    def browse_seg_params_json(self):
        roi = self.current_roi()

        if roi is None:
            QMessageBox.warning(
                self,
                "Chưa chọn ROI",
                "Hãy chọn ROI trước khi chọn seg_params_json.",
            )
            return

        current_path = safe_text(
            self.form_widgets["seg_params_json"].text()
        )

        start_dir = ""

        if current_path:
            path_obj = Path(current_path)

            if path_obj.exists():
                start_dir = str(path_obj.parent)

        json_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn file Segmentation Parameters JSON",
            start_dir,
            "JSON files (*.json);;All files (*.*)",
        )

        if not json_path:
            return

        try:
            with open(json_path, "r", encoding="utf-8-sig") as file:
                validate_seg_params(json.load(file))

        except Exception as exc:
            QMessageBox.critical(
                self,
                "File JSON không hợp lệ",
                f"Không thể đọc JSON:\n\n{exc}",
            )
            return

        try:
            project_root = Path.cwd().resolve()
            selected_path = Path(json_path).resolve()

            stored_path = selected_path.relative_to(
                project_root
            ).as_posix()

        except ValueError:
            stored_path = Path(json_path).resolve().as_posix()

        roi["seg_params_json"] = stored_path
        self.form_widgets["seg_params_json"].setText(stored_path)

        self._refresh_table()
        self._refresh_property_form()

        self.statusBar().showMessage(
            f"Đã gán seg_params_json: {stored_path}",
            5000,
        )

    def apply_property_form(self):
        roi = self.current_roi()

        if roi is None:
            return

        old_roi_id = safe_text(roi.get("roi_id", ""))

        for column, widget in self.form_widgets.items():
            if isinstance(widget, QComboBox):
                roi[column] = widget.currentText()
            else:
                roi[column] = widget.text().strip()

        roi["require_aruco"] = normalize_bool(
            roi.get("require_aruco", "FALSE")
        )

        if not roi["roi_id"]:
            roi["roi_id"] = self.generate_roi_id()

        duplicated = any(
            item is not roi
            and item.get("roi_id", "") == roi["roi_id"]
            for item in self.rois
        )

        if duplicated:
            roi["roi_id"] = old_roi_id

            QMessageBox.warning(
                self,
                "ROI ID bị trùng",
                "ROI ID phải là duy nhất.",
            )
            return

        self.current_roi_id = roi["roi_id"]
        self._refresh_all()

    # ========================================================
    # ROI Table
    # ========================================================

    def _refresh_table(self):
        self.roi_table.blockSignals(True)
        self.roi_table.setRowCount(0)

        for row_index, roi in enumerate(self.rois):
            self.roi_table.insertRow(row_index)

            values = [
                roi.get("roi_id", ""),
                roi.get("check_mode", ""),
                roi.get("model_name", ""),
                f'{roi.get("class_id", "")}: {roi.get("class_name", "")}',
                bbox_label(roi, "detect"),
                bbox_label(roi, "compare"),
                bbox_label(roi, "fix"),
            ]

            for column_index, value in enumerate(values):
                item = QTableWidgetItem(safe_text(value))

                item.setData(
                    Qt.ItemDataRole.UserRole,
                    roi.get("roi_id", ""),
                )

                self.roi_table.setItem(
                    row_index,
                    column_index,
                    item,
                )

        self.roi_table.blockSignals(False)

    def _refresh_table_selection(self):
        self.roi_table.blockSignals(True)
        self.roi_table.clearSelection()

        for row in range(self.roi_table.rowCount()):
            item = self.roi_table.item(row, 0)

            if (
                item is not None
                and item.data(Qt.ItemDataRole.UserRole)
                == self.current_roi_id
            ):
                self.roi_table.selectRow(row)
                break

        self.roi_table.blockSignals(False)

    def _on_table_selection_changed(self):
        selected_items = self.roi_table.selectedItems()

        if not selected_items:
            return

        roi_id = selected_items[0].data(
            Qt.ItemDataRole.UserRole
        )

        if roi_id:
            self.select_roi(str(roi_id))

    def _refresh_all(self):
        self._refresh_table()
        self._refresh_table_selection()
        self._refresh_property_form()

        self.image_view.set_rois(
            self.rois,
            self.current_roi_id,
        )

        self._update_status()

    # ========================================================
    # Image
    # ========================================================

    def import_image(self):
        image_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;All files (*.*)",
        )

        if not image_path:
            return

        if not self.image_view.load_image(image_path):
            QMessageBox.critical(
                self,
                "Không mở được ảnh",
                "Ảnh lỗi hoặc định dạng không được hỗ trợ.",
            )
            return

        self.image_path = image_path

        self.image_info_label.setText(
            f"{Path(image_path).name}\n"
            f"{self.image_view.image_width} x "
            f"{self.image_view.image_height} px"
        )

        self._refresh_all()

    # ========================================================
    # YOLO Preview
    # ========================================================

    def run_yolo_preview(self):
        if not self.image_path:
            QMessageBox.warning(
                self,
                "Chưa có ảnh",
                "Hãy import ảnh trước.",
            )
            return

        roi = self.current_roi()

        if roi is None:
            QMessageBox.warning(
                self,
                "Chưa chọn ROI",
                "Hãy chọn một ROI để chạy YOLO Preview.",
            )
            return

        detect_bbox = bbox_from_roi(roi, "detect")

        if detect_bbox is None:
            QMessageBox.warning(
                self,
                "Thiếu Detect ROI",
                "ROI đang chọn chưa có Detect ROI. Vẽ Detect ROI trước.",
            )
            return

        x1, y1, x2, y2 = detect_bbox

        if x2 <= x1 or y2 <= y1:
            QMessageBox.warning(
                self,
                "Detect ROI không hợp lệ",
                "Detect ROI có kích thước không hợp lệ.",
            )
            return

        model_name = safe_text(roi.get("model_name", ""))
        model = self.get_model_by_name(model_name)

        if model is None:
            QMessageBox.warning(
                self,
                "Chưa chọn model",
                "ROI chưa có model. Hãy gán model cho ROI trước.",
            )
            return

        model_path = safe_text(model.get("path", ""))

        if not model_path or not Path(model_path).exists():
            QMessageBox.warning(
                self,
                "Không tìm thấy model",
                "Đường dẫn model không tồn tại.\n"
                "Hãy import model lại.",
            )
            return

        self.btn_preview.setEnabled(False)
        self.statusBar().showMessage(
            f"Đang chạy YOLO Preview trên Detect ROI ({x1},{y1})-({x2},{y2})..."
        )

        self.worker = YoloWorker(
            model_path,
            self.image_path,
            crop_roi=(int(x1), int(y1), int(x2), int(y2)),
        )

        self.worker.completed.connect(self._on_yolo_completed)
        self.worker.failed.connect(self._on_yolo_failed)
        self.worker.finished.connect(self._on_yolo_finished)

        self.worker.start()

    def _on_yolo_completed(self, detections: list):
        self.image_view.set_preview_detections(detections)

        self.statusBar().showMessage(
            f"YOLO Preview hoàn tất: {len(detections)} detection(s).",
            5000,
        )

    def _on_yolo_failed(self, error_message: str):
        QMessageBox.critical(
            self,
            "YOLO Preview lỗi",
            error_message,
        )

    def _on_yolo_finished(self):
        self.btn_preview.setEnabled(True)

    # ========================================================
    # CSV Import / Export
    # ========================================================

    def _add_model_from_roi_if_needed(self, roi: dict):
        model_name = safe_text(roi.get("model_name", ""))

        if not model_name:
            return

        model = self.get_model_by_name(model_name)

        if model is None:
            model = {
                "name": model_name,
                "path": "",
                "classes": [],
            }
            self.models.append(model)

        class_id = safe_text(roi.get("class_id", ""))
        class_name = safe_text(roi.get("class_name", ""))

        if not class_id and not class_name:
            return

        found = any(
            safe_text(item.get("id", "")) == class_id
            for item in model["classes"]
        )

        if not found:
            model["classes"].append(
                {
                    "id": class_id,
                    "name": class_name,
                }
            )

    def import_csv(self):
        csv_path, _ = QFileDialog.getOpenFileName(
            self,
            "Import ROI CSV",
            "",
            "CSV files (*.csv);;All files (*.*)",
        )

        if not csv_path:
            return

        try:
            with open(
                csv_path,
                "r",
                encoding="utf-8-sig",
                newline="",
            ) as file:
                reader = csv.DictReader(file)

                if not reader.fieldnames:
                    raise ValueError("CSV không có header.")

                missing_columns = [
                    column
                    for column in CSV_COLUMNS
                    if column not in reader.fieldnames
                ]

                if missing_columns:
                    raise ValueError(
                        "CSV thiếu cột:\n"
                        + ", ".join(missing_columns)
                    )

                imported_rois = []

                for row in reader:
                    roi = {
                        column: safe_text(row.get(column, ""))
                        for column in CSV_COLUMNS
                    }

                    roi["require_aruco"] = normalize_bool(
                        roi.get("require_aruco", "FALSE")
                    )

                    if not roi["roi_id"]:
                        roi["roi_id"] = (
                            f"roi_{len(imported_rois) + 1:03d}"
                        )

                    imported_rois.append(roi)

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Import CSV thất bại",
                str(exc),
            )
            return

        self._imported_csv_path = str(Path(csv_path).resolve())
        self.rois = imported_rois

        for roi in self.rois:
            self._add_model_from_roi_if_needed(roi)

        if self.rois:
            self.current_roi_id = self.rois[0]["roi_id"]

            first_camera = safe_text(
                self.rois[0].get("camera", "")
            )

            if first_camera:
                self.camera_edit.setText(first_camera)
        else:
            self.current_roi_id = None

        self._update_model_combo()
        self._refresh_all()

        QMessageBox.information(
            self,
            "Import CSV",
            f"Đã import {len(self.rois)} ROI.",
        )

    def export_csv(self):
        if not self.rois:
            QMessageBox.warning(
                self,
                "Chưa có ROI",
                "Không có ROI để export.",
            )
            return

        issues = self.validate_rois()

        if issues:
            issue_text = "\n".join(
                f"• {issue}"
                for issue in issues[:20]
            )

            if len(issues) > 20:
                issue_text += (
                    f"\n• ... và còn {len(issues) - 20} lỗi/cảnh báo khác."
                )

            answer = QMessageBox.question(
                self,
                "Dữ liệu cần kiểm tra",
                "Phát hiện lỗi/cảnh báo:\n\n"
                f"{issue_text}\n\n"
                "Bạn vẫn muốn export CSV?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
            )

            if answer != QMessageBox.StandardButton.Yes:
                return

        csv_path, _ = QFileDialog.getSaveFileName(
            self,
            "Export ROI CSV",
            "roi_config.csv",
            "CSV files (*.csv)",
        )

        if not csv_path:
            return

        if not csv_path.lower().endswith(".csv"):
            csv_path += ".csv"

        try:
            with open(
                csv_path,
                "w",
                encoding="utf-8-sig",
                newline="",
            ) as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=CSV_COLUMNS,
                    extrasaction="ignore",
                    lineterminator="\n",
                )

                writer.writeheader()

                for roi in self.rois:
                    row = {}

                    for column in CSV_COLUMNS:
                        value = safe_text(roi.get(column, ""))

                        if column == "require_aruco":
                            value = normalize_bool(value)

                        row[column] = value

                    writer.writerow(row)

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Export CSV thất bại",
                str(exc),
            )
            return

        QMessageBox.information(
            self,
            "Export CSV",
            f"Đã export thành công:\n{csv_path}",
        )

    # ========================================================
    # Project JSON
    # ========================================================

    def save_project(self):
        project_path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu ROI Project",
            "roi_project.json",
            "JSON files (*.json)",
        )

        if not project_path:
            return

        if not project_path.lower().endswith(".json"):
            project_path += ".json"

        project_data = {
            "version": 1,
            "image_path": self.image_path,
            "camera": self.camera_edit.text().strip(),
            "models": self.models,
            "rois": self.rois,
        }

        try:
            with open(
                project_path,
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(
                    project_data,
                    file,
                    ensure_ascii=False,
                    indent=2,
                )

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Lưu Project thất bại",
                str(exc),
            )
            return

        QMessageBox.information(
            self,
            "Lưu Project",
            f"Đã lưu project:\n{project_path}",
        )

    def open_project(self):
        project_path, _ = QFileDialog.getOpenFileName(
            self,
            "Mở ROI Project",
            "",
            "JSON files (*.json)",
        )

        if not project_path:
            return

        try:
            with open(
                project_path,
                "r",
                encoding="utf-8",
            ) as file:
                project_data = json.load(file)

            self.image_path = safe_text(
                project_data.get("image_path", "")
            )

            self.models = project_data.get("models", [])

            if not isinstance(self.models, list):
                self.models = []

            for model in self.models:
                model.setdefault("name", "")
                model.setdefault("path", "")
                model.setdefault("classes", [])

            self.rois = project_data.get("rois", [])

            if not isinstance(self.rois, list):
                self.rois = []

            self.camera_edit.setText(
                safe_text(
                    project_data.get("camera", "CAM1")
                ) or "CAM1"
            )

            for roi in self.rois:
                for column in CSV_COLUMNS:
                    roi.setdefault(column, "")

                roi["require_aruco"] = normalize_bool(
                    roi.get("require_aruco", "FALSE")
                )

                self._add_model_from_roi_if_needed(roi)

            if self.rois:
                self.current_roi_id = self.rois[0].get(
                    "roi_id",
                    "",
                )
            else:
                self.current_roi_id = None

            self._update_model_combo()

            if self.image_path and Path(self.image_path).exists():
                self.image_view.load_image(self.image_path)

                self.image_info_label.setText(
                    f"{Path(self.image_path).name}\n"
                    f"{self.image_view.image_width} x "
                    f"{self.image_view.image_height} px"
                )

            else:
                self.image_view.clear_all()

                self.image_info_label.setText(
                    "Không tìm thấy ảnh trong project.\n"
                    "Hãy import ảnh lại."
                )

            self._refresh_all()

        except Exception as exc:
            QMessageBox.critical(
                self,
                "Mở Project thất bại",
                str(exc),
            )
            return

        QMessageBox.information(
            self,
            "Mở Project",
            f"Đã mở project:\n{project_path}",
        )

    # ========================================================
    # Validation
    # ========================================================

    def validate_rois(self):
        issues = []
        seen_roi_ids = set()

        for roi in self.rois:
            roi_id = safe_text(roi.get("roi_id", "")) or "<trống>"

            if roi_id in seen_roi_ids:
                issues.append(f"{roi_id}: roi_id bị trùng.")

            seen_roi_ids.add(roi_id)

            if not safe_text(roi.get("camera", "")):
                issues.append(f"{roi_id}: camera đang trống.")

            # Detect ROI bắt buộc.
            detect_bbox = bbox_from_roi(roi, "detect")

            if detect_bbox is None:
                issues.append(f"{roi_id}: thiếu Detect ROI.")

            else:
                x1, y1, x2, y2 = detect_bbox

                if x2 <= x1 or y2 <= y1:
                    issues.append(
                        f"{roi_id}: Detect ROI không hợp lệ."
                    )

            # Compare ROI tùy chọn.
            compare_values = [
                safe_text(roi.get("compare_x_min", "")),
                safe_text(roi.get("compare_y_min", "")),
                safe_text(roi.get("compare_x_max", "")),
                safe_text(roi.get("compare_y_max", "")),
            ]

            compare_bbox = bbox_from_roi(roi, "compare")

            if any(compare_values) and compare_bbox is None:
                issues.append(
                    f"{roi_id}: Compare ROI chưa đủ tọa độ."
                )

            elif compare_bbox is not None:
                x1, y1, x2, y2 = compare_bbox

                if x2 <= x1 or y2 <= y1:
                    issues.append(
                        f"{roi_id}: Compare ROI không hợp lệ."
                    )

            # Fix ROI tùy chọn.
            fix_values = [
                safe_text(roi.get("fix_x1", "")),
                safe_text(roi.get("fix_y1", "")),
                safe_text(roi.get("fix_x2", "")),
                safe_text(roi.get("fix_y2", "")),
            ]

            fix_bbox = bbox_from_roi(roi, "fix")

            if any(fix_values) and fix_bbox is None:
                issues.append(
                    f"{roi_id}: Fix ROI chưa đủ "
                    "fix_x1, fix_y1, fix_x2, fix_y2."
                )

            elif fix_bbox is not None:
                x1, y1, x2, y2 = fix_bbox

                if x2 <= x1 or y2 <= y1:
                    issues.append(
                        f"{roi_id}: Fix ROI không hợp lệ."
                    )

            # Confidence.
            confidence = safe_text(roi.get("confidence", ""))

            if confidence:
                confidence_value = parse_float(confidence)

                if (
                    confidence_value is None
                    or confidence_value < 0
                    or confidence_value > 1
                ):
                    issues.append(
                        f"{roi_id}: confidence phải trong khoảng 0 đến 1."
                    )

            mode = safe_text(roi.get("check_mode", ""))

            # Count mode.
            if mode == "count":
                min_count = parse_int(roi.get("min_count", ""))
                max_count = parse_int(roi.get("max_count", ""))

                if min_count is None or max_count is None:
                    issues.append(
                        f"{roi_id}: mode=count cần "
                        "min_count và max_count."
                    )

                elif min_count > max_count:
                    issues.append(
                        f"{roi_id}: min_count không được lớn hơn max_count."
                    )

            # Fixed length mode.
            elif mode == "fixed_length":
                min_length = parse_float(
                    roi.get("length_min_mm", "")
                )
                max_length = parse_float(
                    roi.get("length_max_mm", "")
                )

                if min_length is None or max_length is None:
                    issues.append(
                        f"{roi_id}: mode=fixed_length cần "
                        "length_min_mm và length_max_mm."
                    )

                elif min_length > max_length:
                    issues.append(
                        f"{roi_id}: length_min_mm không được lớn hơn "
                        "length_max_mm."
                    )

            # Thickness mode.
            elif mode == "measure_thickness":
                min_width = parse_float(
                    roi.get("width_min_mm", "")
                )
                max_width = parse_float(
                    roi.get("width_max_mm", "")
                )

                if min_width is None or max_width is None:
                    issues.append(
                        f"{roi_id}: mode=measure_thickness cần "
                        "width_min_mm và width_max_mm."
                    )

                elif min_width > max_width:
                    issues.append(
                        f"{roi_id}: width_min_mm không được lớn hơn "
                        "width_max_mm."
                    )

            # BBox area mode.
            elif mode == "bbox_area":
                min_area = parse_float(
                    roi.get("bbox_area_min_mm2", "")
                )
                max_area = parse_float(
                    roi.get("bbox_area_max_mm2", "")
                )

                if min_area is None or max_area is None:
                    issues.append(
                        f"{roi_id}: mode=bbox_area cần "
                        "bbox_area_min_mm2 và bbox_area_max_mm2."
                    )

                elif min_area > max_area:
                    issues.append(
                        f"{roi_id}: bbox_area_min_mm2 không được lớn hơn "
                        "bbox_area_max_mm2."
                    )

            # Keypoint angle mode.
            elif mode == "keypoint_angle":
                required_fields = [
                    "keypoint_idx_1",
                    "keypoint_idx_2",
                    "expected_angle",
                    "angle_tolerance",
                ]

                missing = [
                    field
                    for field in required_fields
                    if not safe_text(roi.get(field, ""))
                ]

                if missing:
                    issues.append(
                        f"{roi_id}: mode=keypoint_angle thiếu "
                        + ", ".join(missing)
                    )

            # ArUco validation.
            if normalize_bool(roi.get("require_aruco", "FALSE")) == "TRUE":
                required_aruco_fields = [
                    "aruco_marker_size_mm",
                    "aruco_dict",
                    "aruco_id",
                ]

                missing = [
                    field
                    for field in required_aruco_fields
                    if not safe_text(roi.get(field, ""))
                ]

                if missing:
                    issues.append(
                        f"{roi_id}: require_aruco=TRUE nhưng thiếu "
                        + ", ".join(missing)
                    )

        return issues

    def show_validation_result(self):
        issues = self.validate_rois()

        if not issues:
            QMessageBox.information(
                self,
                "Kiểm tra dữ liệu",
                "Dữ liệu hợp lệ theo các kiểm tra cơ bản.",
            )
            return

        text = "\n".join(f"• {issue}" for issue in issues)

        QMessageBox.warning(
            self,
            "Kết quả kiểm tra",
            text,
        )

    # ========================================================
    # Status
    # ========================================================

    def _update_status(self):
        if self.image_view.image_item is None:
            image_text = "Không có ảnh"
        else:
            image_text = (
                f"Ảnh: {self.image_view.image_width} x "
                f"{self.image_view.image_height}px"
            )

        self.statusBar().showMessage(
            f"{image_text} | ROI: {len(self.rois)} | "
            f"Đang chọn: {self.current_roi_id or '-'}"
        )


# ============================================================
# Main
# ============================================================

def main():
    app = QApplication(sys.argv)

    app.setApplicationName("Industrial ROI CSV Editor")
    app.setStyle("Fusion")

    window = RoiInspectorMainWindow()
    window.show()

    sys.exit(app.exec())


if __name__ == "__main__":
    main()